"""Product-addressed binary corrective memory and stabilized query transformer."""

import torch
from torch import nn
from torch.nn import functional as F

from . import event17

VOCABS = (256, 4096, 16384)
SIZES = event17.SIZES[1:]
LAYOUT = ((599, 614, 443), (949, 980, 1481), (1897, 2038, 2622), (3795, 4142, 5705))


def fields(tokens):
    raw = tokens[..., :8]
    start = (raw >= 16).long().argmax(-1, keepdim=True)
    aligned = raw.gather(-1, (start + torch.arange(8, device=raw.device)) % 8)
    high = tokens[..., 8] if tokens.size(-1) == 9 else torch.zeros_like(raw[..., 0])
    return aligned, high


def features(tokens):
    x, h = fields(tokens)
    return torch.cat(
        (F.one_hot(x, 19).flatten(-2), F.one_hot(h // 8, 8), F.one_hot(h % 8, 8)), -1
    ).float(), h * 256 + x[..., 1] * 16 + x[..., 2]


class Transformer(event17.Transformer):
    feature_fn = staticmethod(features)
    position_scale = 0.025

    def __init__(self, size):
        super().__init__(size, 4096)

    def output(self, x):
        return self.head(F.layer_norm(x, (self.width,)))


class Tron(nn.Module):
    # Three interleaved replicas of the same learned 16-bit code.
    def __init__(self, size):
        super().__init__()
        a, b, c = LAYOUT[SIZES.index(size)]
        self.encode = nn.Sequential(
            nn.Linear(19, a, False),
            nn.GELU(),
            nn.Linear(a, b, False),
            nn.GELU(),
            nn.Linear(b, 16, False),
        )
        self.decode = nn.Sequential(
            nn.Linear(18, c, False), nn.GELU(), nn.Linear(c, 8, False)
        )
        self.gate = nn.Parameter(torch.zeros(3))
        self.rows = 16384
        self.cut = ""
        self.register_buffer("bits", 1 << torch.arange(16))

    def cost(self, n, queries=1):
        a, b, c = (
            self.encode[0].out_features,
            self.encode[2].out_features,
            self.decode[0].out_features,
        )
        return n * (4 * 19 * a + 6 * (a * b + 16 * b)) + queries * 6 * 26 * c

    def address(self, x, h):
        return (h * 256 + x[..., 1] * 16 + x[..., 2]) % self.rows

    def write(self, tokens):
        x, h = fields(tokens)
        reward = x[..., 5]
        valid = (
            self.gate[reward] >= 0
            if self.cut != "open"
            else torch.ones_like(reward, dtype=torch.bool)
        )
        v = torch.cat((F.one_hot(x[..., 3:5], 8).flatten(-2), F.one_hot(reward, 3)), -1)
        logits = self.encode(v.float()).float()
        soft = F.layer_norm(logits, (16,)).tanh()
        hard = (soft >= 0).float() * 2 - 1
        return self.address(x, h), valid, hard + (soft - soft.detach())

    def read(self, code, x):
        return self.decode(torch.cat((code, F.one_hot(x[..., 6], 2).float()), -1))

    def forward(self, tokens, query):
        # Last accepted event per queried address, including repeated corrections.
        k, ok, code = self.write(tokens)
        x, h = fields(query)
        hit = (self.address(x, h).unsqueeze(-1) == k[:, None, :]) & ok[:, None, :]
        last = (hit * torch.arange(1, k.size(1) + 1, device=k.device)).amax(-1)
        bank = F.pad(code, (0, 0, 1, 0))
        return self.read(bank.gather(1, last.unsqueeze(-1).expand(-1, -1, 16)), x)

    def feed(self, tokens, state=None):
        if state is None:
            state = torch.zeros(
                len(tokens), 3, self.rows, dtype=torch.int16, device=tokens.device
            )
        for chunk in tokens.split(4096, 1):
            k, ok, code = self.write(chunk)
            packed = ((code > 0) * self.bits).sum(-1).short()
            last = k.new_zeros(len(k), self.rows)
            pos = torch.arange(1, k.size(1) + 1, device=k.device)
            last.scatter_reduce_(1, k, ok * pos, "amax")
            value = packed.gather(1, (last - 1).clamp_min(0))
            state.copy_(torch.where(last[:, None, :] > 0, value[:, None, :], state))
        return state

    def ask(self, state, query):
        x, h = fields(query)
        k = self.address(x, h)
        a, b, c = state.gather(2, k[:, None, :].expand(-1, 3, -1)).unbind(1)
        word = a if self.cut == "raw" else (a & b) | (b & c) | (a & c)
        return self.read(
            ((word.long().unsqueeze(-1) & self.bits) != 0).float() * 2 - 1, x
        )
