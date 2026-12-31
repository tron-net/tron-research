"""Time-major token models. Each batch lane is an independent stream."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from slate.columns import MemoryColumns
from slate.fields import bridgeRead, coefficients, transmit
from slate.kernels import scan
from slate.logic import LogicStack
from slate.memory import rms
from slate.planar import FieldConfig, FieldPlane, selectSites


@dataclass
class Config:
    vocab: int = 257
    width: int = 512
    layers: int = 8
    context: int = 512  # Only the control has a position limit.
    inner: int = 0  # Optional transformer feed-forward width.


def previous(initial, history):
    return torch.cat((initial[None], history[:-1]))


def advance(keep, add, initial):
    # Batch and lane together give the Triton scan many independent tiles.
    return scan(keep.flatten(1), add.flatten(1), initial.flatten()).view_as(add)


class Plane(FieldPlane):
    """Batched Slate field with one delay, private registers and a gated release."""
    def __init__(self, cfg):
        super().__init__(cfg)
        self.mix = nn.Linear(cfg.width, 4*cfg.width, bias=False)
        self.release = nn.Linear(2*cfg.width, cfg.width, bias=False)

    def forward(self, x, state):
        t, b, d = x.shape
        c = self.cfg
        u = rms(x)
        lag, register = state if state is not None else (
            torch.zeros_like(u[0]), x.new_zeros(b, c.hidden))
        z, gate, clock = self.drive(u + self.lag(previous(lag, u))).float().view(
            t*b, 3, c.rows*c.cols, -1).unbind(1)
        score = (self.charge*z).sum(-1) + self.bias[0]
        strength = (self.strength*gate).sum(-1) + self.bias[1]
        sites, pulse, gain = selectSites(score, strength, c)
        field = transmit(z, sites, pulse, gain, c.rows, c.cols, c.mode).flatten(1)
        keep, add = coefficients(z.flatten(1), clock.flatten(1), None, c.mode, register=True)
        history = advance(keep.view(t, b, -1), add.view(t, b, -1), register)
        prior = previous(register, history).flatten(0, 1)
        signal = bridgeRead(field, prior, gate.flatten(1), z.flatten(1).contiguous(), None)
        x = x + self.out(signal.view(t, b, -1))/c.layers**.5
        a, v = self.mix(rms(x)).chunk(2, -1)
        x = x + self.release(F.silu(a)*v)/c.layers**.5
        return x, (u[-1].detach().clone(), history[-1].detach().clone())


class Plastic(MemoryColumns):
    """Repurpose Slate address bits as independent overwrite contacts."""
    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg.width == 32:
            self.address = nn.Linear(8, 4, bias=False)
        n = self.address.out_features
        self.inhibition = 2.0
        self.threshold = nn.Parameter(torch.linspace(.1, 1.55, n).repeat(4, 1))
        self.query = nn.Linear(cfg.width//4, n)

    def forward(self, x, state):
        t, b, d = x.shape
        u = rms(x).view(t, b, 4, -1)
        raw = self.address(u).float() - self.threshold
        values = self.write(u).float().tanh().view(t, b, 4, raw.size(-1), -1)
        rate, bank = state if state is not None else (
            torch.zeros_like(raw[0]), torch.zeros_like(values[0]))
        # Homeostatic inhibition from recent candidate spikes. Use only prior ticks.
        spikes = (raw.detach() > 0).float()
        rates = advance(torch.full_like(raw, .96875), spikes/32, rate)
        voltage = raw - self.inhibition*previous(rate, rates)
        p = (2*voltage).sigmoid()
        fire = ((voltage > 0).float() + (p-p.detach())).unsqueeze(-1)
        saved = advance((1-fire).expand_as(values), values*fire, bank)
        prior = previous(bank, saved).flatten(-2)
        change = (prior-values.flatten(-2)).abs()
        gate = self.query(u).float().unsqueeze(-1).expand_as(values).flatten(-2)
        gate = (gate + self.root*u - F.softplus(self.drift)*change).sigmoid()
        update = self.read(gate*prior)*self.release
        return x + update.flatten(2), (rates[-1].detach().clone(), saved[-1].detach().clone())


class LanguageModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab, cfg.width)
        nn.init.normal_(self.embedding.weight, std=.02)
        self.output = nn.Linear(cfg.width, cfg.width, bias=False)

    def logits(self, x):
        return F.linear(rms(self.output(rms(x)).float()), self.embedding.weight)


class TronChat(LanguageModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        side = 2 if cfg.width == 32 else 4
        c = FieldConfig(width=cfg.width, layers=cfg.layers, hidden=2*cfg.width,
                        rank=cfg.width//2, rows=side, cols=side, k=side**2//2)
        self.planes = nn.ModuleList(Plane(c) for _ in range(c.layers))
        self.columns = Plastic(c)
        self.logic = LogicStack(c)
        self.halt = nn.Linear(c.width, 1)

    def forward(self, ids, state=None):
        x = self.embedding(ids)*self.cfg.width**.5
        layers, memory = state if state is not None else ([None]*len(self.planes), None)
        carry = []
        for i, plane in enumerate(self.planes):
            x, tail = plane(x, layers[i])
            carry.append(tail)
            if i == (len(self.planes)-1)//2:
                x, memory = self.columns(x, memory)
                h = self.logic(x.flatten(0, 1))
                p = self.halt(rms(h)).float().sigmoid()
                more = (p < .5).float() + (p.detach()-p)
                if self.training or len(h) > 1 or bool(more.item()):
                    h = h + more*(self.logic(h)-h)
                x = h.view_as(x)
        return self.logits(x), (carry, memory)


class Transformer(LanguageModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.position = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(cfg.width, max(1, cfg.width//64), cfg.inner or 5*cfg.width,
                                       dropout=0., activation='gelu', norm_first=True)
            for _ in range(cfg.layers))

    def forward(self, ids, state=None):
        prefix = ids if state is None else torch.cat((state, ids))
        prefix = prefix[-self.cfg.context:]
        x = self.embedding(prefix)*self.cfg.width**.5 + self.position.weight[:len(prefix), None]
        mask = torch.ones(len(x), len(x), device=x.device, dtype=torch.bool).triu(1)
        for block in self.blocks:
            x = block(x, src_mask=mask, is_causal=True)
        return self.logits(x[-len(ids):]), prefix.detach()
