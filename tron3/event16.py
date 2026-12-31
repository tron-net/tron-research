"""Corrective event memory and matched sequence controls. Batch first."""

import math

import torch
from torch import nn
from torch.nn import functional as F

# Events contain an anchored phrase at a variable offset in eight tokens.
# Use the same local token features for every architecture.
D = 8 * 19
SIZES = (50000, 100000, 200000, 400000)


def features(tokens, mute=False):
    # Only routing uses relative position. Dense networks see the raw
    # sequence in absolute order, including distractors and filler.
    anchor = (tokens >= 16).long().argmax(-1, keepdim=True)
    a, b = tokens.gather(-1, anchor + torch.arange(1, 3, device=tokens.device)).unbind(
        -1
    )
    if mute:
        tokens = tokens.scatter(-1, anchor + 5, 0)
    return F.one_hot(tokens, 19).flatten(-2).float(), a * 16 + b


class Tron(nn.Module):
    features = staticmethod(features)
    block_size = 512

    def __init__(self, size):
        super().__init__()
        self.rows = (32, 64, 128, 256)[SIZES.index(size)]
        self.width = self.rows // 4 + 24
        self.layers(
            D, round((size - (self.width + D + 8) * self.width) / (D + 2 * self.width))
        )

    def layers(self, D, h):
        w = self.width
        self.decode = nn.Sequential(
            nn.Linear(w + D, w, False), nn.GELU(), nn.Linear(w, 8, False)
        )
        self.encode = nn.Sequential(
            nn.Linear(D, h, False), nn.GELU(), nn.Linear(h, 2 * w, False)
        )

    def writes(self, x, cut):
        v, g = self.encode(x).chunk(2, -1)
        gain = g.sigmoid()
        return gain * v.tanh(), torch.ones_like(gain) if cut == "add" else 1 - gain

    def forward(self, tokens, query):
        # Exact final-row projection of the affine scan during meta-training.
        x, k = self.features(tokens)
        q, i = self.features(query)
        add, keep = self.writes(x, "")
        hit = (k % self.rows == i % self.rows).unsqueeze(-1)
        # CUDA autocast promotes cumprod output to fp32. Match its input so
        # backward can scatter gradients when a saturated gate makes keep zero.
        factors = torch.where(hit, keep, 1.0).float()
        suffix = factors.flip(1).cumprod(1).flip(1)
        read = (hit * add * F.pad(suffix[:, 1:], (0, 0, 0, 1), value=1.0)).sum(
            1, keepdim=True
        )
        return self.decode(torch.cat((read, q), -1))

    def feed(self, tokens, state=None, cut=""):
        if state is None:
            state = torch.zeros(
                len(tokens), self.rows, self.width, device=tokens.device
            )
        if cut == "off":
            return state
        # Group writes by row, preserving order. Parallel suffix products
        # in log space avoid a Python loop over long interference streams.
        for block in tokens.split(self.block_size, 1):
            x, k = self.features(block, cut == "mute")
            add, keep = self.writes(x, cut)
            idx = (
                k % self.rows
                + torch.arange(len(k), device=k.device)[:, None] * self.rows
            ).flatten()
            order = idx.argsort(stable=True).flip(0)
            rows = idx[order]
            log = keep.flatten(0, 1)[order].double().clamp_min(1e-30).log()
            prefix = log.cumsum(0) - log
            start = torch.ones_like(rows, dtype=torch.bool)
            start[1:] = rows[1:] != rows[:-1]
            offsets = (
                torch.where(start, torch.arange(len(rows), device=k.device), 0)
                .cummax(0)
                .values
            )
            weight = (prefix - prefix[offsets]).exp().float()
            flat = state.flatten(0, 1)
            flat.mul_(torch.zeros_like(flat).index_add_(0, rows, log.float()).exp_())
            flat.index_add_(0, rows, weight * add.flatten(0, 1)[order])
        return state

    def ask(self, state, query):
        q, i = self.features(query)
        read = state[torch.arange(len(i), device=i.device)[:, None], i % self.rows]
        return self.decode(torch.cat((read, q), -1))


class Control(nn.Module):
    def __init__(self, size, arm):
        super().__init__()
        self.arm = arm
        if arm == "gru":
            w = round((math.sqrt((3 * D + 8) ** 2 + 12 * size) - (3 * D + 8)) / 6)
            self.core = nn.GRU(D, w, batch_first=True, bias=False)
        else:
            w = 4 * round(math.sqrt(size / 10) / 4)
            h = round((size - (D + 10) * w - 4 * w * w) / (2 * w))
            self.project = nn.Linear(D, w, False)
            self.core = nn.TransformerEncoderLayer(
                w, 4, h, dropout=0, batch_first=True, norm_first=True, bias=False
            )
        self.head = nn.Linear(w, 8, False)
        self.width = w

    def feed(self, tokens, state=None, cut=""):
        if self.arm == "gru":
            for block in tokens.split(512, 1):
                state = self.core(features(block)[0], state)[1]
            return state
        history = tokens if state is None else torch.cat((state, tokens), 1)
        return history[:, -8:].clone() if self.arm == "window" else history

    def ask(self, state, query):
        q = features(query)[0]
        if self.arm == "gru":
            z = self.core(q.reshape(-1, 1, D), state.repeat_interleave(q.size(1), 1))[0]
            return self.head(z.reshape(*q.shape[:2], -1))
        block = self.core
        z = self.project(features(state)[0])
        pos = torch.arange(-z.size(1), 1, device=z.device)[:, None]
        angle = pos * 10000.0 ** (
            -torch.arange(self.width // 2, device=z.device) * 2 / self.width
        )
        p = 0.15 * torch.cat((angle.sin(), angle.cos()), -1)
        y = self.project(q) + p[-1]
        context = block.norm1(z + p[:-1])
        answers = []
        for item in y.split(1, 1):
            last = block.norm1(item)
            kv = torch.cat((context, last), 1)
            u = item + block.self_attn(last, kv, kv, need_weights=False)[0]
            answers.append(
                self.head(
                    u + block.linear2(block.activation(block.linear1(block.norm2(u))))
                )
            )
        return torch.cat(answers, 1)

    def forward(self, tokens, query):
        return self.ask(self.feed(tokens), query)
