"""Fixed-size decaying Hebbian matrices with parallel training in 64-tick tiles."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from .model import Config, LanguageModel, previous

LOCAL = 'local'
LONG = 'long'
SUCCESSOR = 'successor'
ARMS = (LOCAL, LONG, SUCCESSOR)
TILE = 64


@dataclass
class FastConfig(Config):
    arm: str = 'long'


class Synapses(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        d = cfg.width
        self.heads = max(2, d//64)
        self.successor = cfg.arm == SUCCESSOR and index % 2 == 0
        self.norm = nn.RMSNorm(d, eps=1e-5)
        self.drive = nn.Linear(d, 4*d, bias=False)
        self.release = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.RMSNorm(d, eps=1e-5), nn.Linear(d, cfg.inner, bias=False),
                                nn.GELU(approximate='tanh'), nn.Linear(cfg.inner, d, bias=False))
        self.scale = cfg.layers**-.5
        # e-folding times in ticks
        times = torch.logspace(.6, 2 if cfg.arm == LOCAL else 3.5, self.heads)
        self.register_buffer('rate', -1/times[:, None, None])

    def memory(self, q, k, v, initial):
        # B,H,T,D. S[t] = decay*S[t-1] + k[t]^T v[t], read q[t] S[t].
        b, h, t, d = q.shape
        if t == 1:
            tail = self.rate.exp()*initial + k.float().transpose(-2, -1)*v.float()
            return q @ tail, tail
        w = min(TILE, t)
        n = (t+w-1)//w
        def tiles(x):
            if n*w != t:
                x = F.pad(x, (0, 0, 0, n*w-t))
            return x.contiguous().view(b, h, n, w, d)
        q, k, v = map(tiles, (q, k, v))
        tick = torch.arange(w, device=q.device)
        def causal(i, stride):
            delta = i[:, None]-i
            return (self.rate*stride*delta.clamp_min(0)).exp().tril()
        local = ((q @ k.transpose(-1, -2))*causal(tick, 1)[:, None].to(q.dtype)) @ v
        # Each tile contributes one matrix at its end. Shift before summing
        # to get the state entering each tile, plus one final state.
        weight = (self.rate*(w-1-tick)).exp().unsqueeze(-1)
        writes = k.transpose(-1, -2) @ (v*weight.to(v.dtype))
        seq = torch.cat((initial.to(writes.dtype).unsqueeze(2), writes), 2)
        sums = causal(torch.arange(n+1, device=q.device), w) @ seq.flatten(-2)
        states = sums.view_as(seq)
        read = q @ states[:, :, :-1]
        fade = (self.rate*(tick+1)).exp().unsqueeze(-1)
        result = local + read*fade.to(read.dtype)
        # Undo trailing decay for partially filled inference tiles.
        return result.flatten(2, 3)[:, :, :t], states[:, :, -1].float()*(self.rate*(t-n*w)).exp()

    def forward(self, x, state, carry=True):
        t, b, d = x.shape
        h = self.heads
        u = self.norm(x)
        lag, initial = state if state is not None else (
            torch.zeros_like(u[0]), x.new_zeros(b, h, d//h, d//h))
        # Keep a direct path for current identity alongside delayed features.
        shift = d//4
        mixed = torch.cat((previous(lag[:, :shift], u[:, :, :shift]), u[:, :, shift:]), -1)
        q, k, v, gate = self.drive(mixed).chunk(4, -1)
        if self.successor:
            key = k[-1]
            k = previous(torch.zeros_like(k[0]) if state is None else lag[:, shift:].to(k.dtype), k)
        def heads(z):
            return z.view(t, b, h, -1).permute(1, 2, 0, 3)
        read, tail = self.memory(heads(q), heads(k), heads(v), initial)
        read = F.rms_norm(read, (d//h,), eps=1e-5).permute(2, 0, 1, 3).reshape_as(x)
        x = x + self.release(read*F.silu(gate))*self.scale
        if not carry:
            return x + self.ff(x)*self.scale
        lag = torch.cat((u[-1, :, :shift], key), -1) if self.successor else u[-1]
        return x + self.ff(x)*self.scale, (lag.detach().clone(), tail.detach().clone())


class FastTron(LanguageModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg.arm not in ARMS:
            raise ValueError(cfg.arm)
        self.layers = nn.ModuleList(Synapses(cfg, i) for i in range(cfg.layers))

    def forward(self, ids, state=None):
        x = self.embedding(ids)*self.cfg.width**.5
        carry = []
        for i, layer in enumerate(self.layers):
            x, tail = layer(x, None if state is None else state[i])
            carry.append(tail)
        return self.logits(x), carry

    def training_logits(self, ids, block):
        # Each training lane starts empty. Skip all detached inference copies.
        x = self.embedding(ids)*self.cfg.width**.5
        for layer in self.layers:
            x = block(layer, x)
        return self.logits(x)

    def flops(self, length):
        c = self.cfg
        d = c.width
        w = min(length, TILE)
        n = (length+w-1)//w
        head = d//self.layers[0].heads
        # Include dense masked tiles, summary write/read and summary scan.
        extra = (2*n*w*d*(w+head)+(n+1)**2*d*head)/length
        return int(6*(d*c.vocab+d*d+c.layers*(5*d*d+2*d*c.inner+extra)))
