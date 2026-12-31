"""Independent parameter-matched controls. Neither module is used inside Slate."""

import torch
from torch import nn
from torch.nn import functional as fn

from .imprint import Imprint
from .kernels import scan
from .memory import Literal
from .model import copyGate, makeReadout, scoreDistribution, scoreTargets


def attentionShape(name, width):
    tiny = width == 32
    if name == "band":
        name = "local"
    window = {"transformer": 32 if tiny else 1024,
              "full": 128 if tiny else 2048, "local": 8 if tiny else 128}[name]
    head = 8 if tiny and name == "local" else min(width, 64)
    return head, window


def queryBlock(width):
    return 1 if width == 32 else 32


def bandMask(pos, window, block):
    """Each block covers its own queries plus window-1 earlier keys."""
    offsets = torch.arange(block, device=pos.device)
    keys = torch.arange(window+block-1, device=pos.device)
    age = offsets[:, None]+window-1-keys
    depth = fn.pad(pos, (0, -len(pos) % block)).view(-1, 1, block, 1)
    return (age >= 0) & (age < window) & (age <= depth)


def bandAttention(q, k, v, allowed):
    heads, length, width = q.shape
    block, span = allowed.shape[-2:]
    pad = -length % block
    queries = fn.pad(q, (0, 0, 0, pad)).view(heads, -1, block, width).transpose(0, 1)

    def windows(tensor):
        padded = fn.pad(tensor, (0, 0, span-block, pad))
        return padded.unfold(1, span, block).permute(1, 0, 3, 2)

    result = fn.scaled_dot_product_attention(queries, windows(k), windows(v), allowed)
    return result.transpose(1, 2).reshape(-1, heads*width)[:length]


class TransformerBlock(nn.Module):
    def __init__(self, width, inner, window, head=None):
        super().__init__()
        self.window = window
        self.head = head or min(64, width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, 2*inner, bias=False)
        self.down = nn.Linear(inner, width, bias=False)
        self.pre = nn.RMSNorm(width, eps=1e-6)
        self.mid = nn.RMSNorm(width, eps=1e-6)

    def forward(self, x, state, position, layout=None, allowed=None):
        t = len(x)
        now = layout.pos if layout is not None else torch.arange(position, position+t, device=x.device)
        angles = now[:, None] * 10000.**(-torch.arange(0, self.head, 2, device=x.device)/self.head)

        def rotate(y):
            a, b = y.float().chunk(2, -1)
            c, s = angles.cos(), angles.sin()
            return torch.cat((a*c-b*s, a*s+b*c), -1).to(y.dtype)

        q, k, v = self.qkv(self.pre(x)).view(t, 3, -1, self.head).permute(1, 2, 0, 3)
        q, k = rotate(q), rotate(k)
        if state is not None:
            k = torch.cat((state[0], k), 1)
            v = torch.cat((state[1], v), 1)
        if allowed is None and (state is not None or t > self.window):
            past = torch.arange(position+t-k.size(1), position+t, device=x.device)
            delta = now[:, None] - past
            allowed = (delta >= 0) & (delta < self.window)
        if allowed is not None and allowed.ndim == 4:
            mixed = bandAttention(q, k, v, allowed)
        else:
            result = fn.scaled_dot_product_attention(q[None], k[None], v[None], allowed,
                                                     is_causal=allowed is None)
            mixed = result[0].transpose(0, 1).reshape(t, -1)
        x = x + self.out(mixed)
        gate, content = self.up(self.mid(x)).chunk(2, -1)
        carry = () if layout is not None else tuple(y[:, 1-self.window:].detach().clone() for y in (k, v))
        return x + self.down(fn.silu(gate)*content), carry


class SelectiveBlock(nn.Module):
    """Real diagonal input-selective SSM, four states/channel, causal conv and skip."""

    def __init__(self, width, inner, fastScan=True):
        super().__init__()
        self.fastScan = fastScan
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.project = nn.Linear(width, 3*inner, bias=False)
        self.conv = nn.Conv1d(inner, inner, 4, groups=inner, bias=False)
        self.bc = nn.Linear(inner, 8, bias=False)
        self.logRate = nn.Parameter(torch.arange(1., 5.).log().repeat(inner, 1))
        self.skip = nn.Parameter(torch.ones(inner))
        self.out = nn.Linear(inner, width, bias=False)

    def forward(self, x, state, position, layout=None, allowed=None):
        u, gate, delta = self.project(self.norm(x)).chunk(3, -1)
        if state is None:
            state = (u.new_zeros(3, u.size(1)), torch.zeros_like(self.logRate))
        context = torch.cat((state[0], u))
        if layout is None:
            signal = fn.silu(self.conv(context.T[None])[0].T).float()
        else:
            # Causal width four: suppress taps reaching into the previous record.
            taps = context.unfold(0, 4, 1)
            valid = layout.pos[:, None] >= torch.arange(3, -1, -1, device=x.device)
            weights = self.conv.weight[:, 0].to(u.dtype)
            signal = fn.silu((taps*weights*valid[:, None]).sum(-1)).float()
        b, c = self.bc(signal).float().chunk(2, -1)
        step = fn.softplus(delta.float() - 2)
        keep = torch.exp(-step[..., None]*self.logRate.exp())
        if layout is not None:
            keep = keep.masked_fill((layout.pos == 0)[:, None, None], 0.)
        add = (step*signal)[..., None]*b[:, None]
        history = scan(keep, add, state[1], self.fastScan)
        response = (history*c[:, None]).sum(-1) + self.skip*signal
        carry = (context[-3:].detach().clone(), history[-1].detach().clone())
        return x + self.out(response*fn.silu(gate)), carry


class Control(nn.Module):
    def __init__(self, name, config):
        super().__init__()
        augmented = name.endswith("Imprint")
        tape = name.endswith("Literal")
        name = name.removesuffix("Imprint").removesuffix("Literal")
        d = config.width
        tiny = d == 32
        self.lexicon = nn.Parameter(torch.randn(config.vocab, d)/d**.5)
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.banded = name == "band"
        if name in ("transformer", "full", "local", "band"):
            head, window = attentionShape(name, d)
            self.blocks = nn.ModuleList(TransformerBlock(d, 20 if tiny else 1344, window, head)
                                        for _ in range(1 if tiny else getattr(config, "attentionLayers", 12)))
        elif name == "mamba":
            self.blocks = nn.ModuleList(SelectiveBlock(d, 40 if tiny else 1056, config.fastScan)
                                        for _ in range(1 if tiny else 17))
        else:
            raise ValueError(name)
        self.readout = makeReadout(config)
        self.imprint = Imprint(d, "imprint") if augmented else None
        self.literal = Literal(config) if tape else None
        if tape:
            self.copy = copyGate(d)
        self.scoreTargets = scoreTargets

    def forward(self, ids, state=None, targets=None, lastOnly=False, layout=None, targetOnly=False):
        x = self.lexicon[ids]
        allowed = None
        if layout is not None:
            if state is not None:
                raise ValueError("independent packs cannot take stream state")
            if self.banded:
                allowed = bandMask(layout.pos, self.blocks[0].window, queryBlock(x.size(1)))
            elif isinstance(self.blocks[0], TransformerBlock):
                delta = layout.pos[:, None]-layout.pos
                allowed = ((layout.doc[:, None] == layout.doc) &
                           (delta >= 0) & (delta < self.blocks[0].window))
        position, previous = state or (0, [None]*len(self.blocks))
        carries = []
        for block, prior in zip(self.blocks, previous):
            x, carry = block(x, prior, position, layout, allowed)
            carries.append(carry)
        features = self.norm(x[-1:] if lastOnly and not self.imprint else x)
        y = features[-1:] if lastOnly else features
        logits = fn.linear(self.readout(y), self.lexicon)
        norms = [part.float().norm() for carry in carries for part in carry]
        stats = dict(stateNorm=torch.stack(norms).norm()) if norms else {}
        gate = candidates = None
        if self.literal is not None:
            tape = dict(position=position)
            if layout is None:
                if state is None:
                    tape.update(anchors=ids.new_full((15,), -1), banks=ids.new_full((3*self.literal.slots,), -1),
                                ring=ids.new_zeros(self.literal.ringSize, dtype=torch.int16))
                else:
                    # Literal mutates its tables; preserve the committed stream on rollback.
                    anchors, banks, ring = previous[-1]
                    tape.update(anchors=anchors, banks=banks.clone(), ring=ring.clone())
            candidates = self.literal(ids, tape, layout)
            if layout is None:
                carries.append((tape["anchors"], tape["banks"], tape["ring"]))
            if lastOnly:
                candidates = candidates[-1:]
            gate = self.copy(y).float()
            stats.update(candidate=candidates, literalHits=(candidates >= 0).float().mean())
        scores = (self.scoreTargets(logits, targets, gate, candidates, needWinner=False)[0] if targetOnly
                  else scoreDistribution(logits, gate, candidates))
        if self.imprint:
            scores, history, stats["imprintRate"] = self.imprint(
                scores, ids, features, previous[-1] if state else None,
                None if layout is None else layout.pos, targets if targetOnly else None)
            if history is not None:
                carries.append(history)
        state = (position+len(ids), carries) if layout is None else None
        return scores, state, x.new_zeros(()), stats
