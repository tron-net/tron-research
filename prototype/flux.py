"""CPU oracle for one TRON–Flux plane. Use float32 or float64, small inputs only."""

import math

import torch
from torch import nn


def affineScan(keep, add, start):
    """Inclusive prefix states along axis 1, work O(T), span O(log T)."""
    length = keep.shape[1]
    if length == 1:
        return keep * start[:, None] + add
    even = slice(0, length-1, 2)
    odd = slice(1, length, 2)
    paired = affineScan(keep[:, odd]*keep[:, even],
                        keep[:, odd]*add[:, even]+add[:, odd], start)
    prior = torch.cat((start[:, None], paired), dim=1)[:, : (length+1)//2]
    singles = keep[:, ::2]*prior + add[:, ::2]
    pairs = torch.stack((singles[:, :length//2], paired), dim=2).flatten(1, 2)
    return torch.cat((pairs, singles[:, -1:]), dim=1) if length % 2 else pairs


def disk(field):
    return field * torch.rsqrt(field.square().sum(-1, keepdim=True) + .25**2)


def exchange(a, b, target, source, spins):
    # A z + i [diag(target) B z - B diag(source) z], without expanding edges.
    shift = target.unsqueeze(-1)*(b @ spins) - b @ (source.unsqueeze(-1)*spins)
    return a @ spins + torch.stack((-shift[..., 1], shift[..., 0]), -1)


def settle(field, memory, a, b, gain, sweeps):
    """field [...,2,b,2], memory [...,2,b], a/b [...,b,b], gain [...,1,1]."""
    if sweeps < 1:
        raise ValueError("at least one sweep required")
    leftField, rightField = field.unbind(-3)
    leftTrace, rightTrace = memory.unbind(-2)
    right = disk(rightField)
    for _ in range(sweeps):
        left = disk(leftField + gain*exchange(a, b, leftTrace, rightTrace, right))
        right = disk(rightField + gain*exchange(a.mT, b.mT, rightTrace, leftTrace, left))
    return torch.stack((left, right), -3)


class FluxLayer(nn.Module):
    def __init__(self, width, shore, routes, layers, index=0):
        super().__init__()
        if min(width, shore, routes, layers) < 1 or width % (2*shore):
            raise ValueError("positive sizes and whole bipartite groups required")
        self.width = width
        self.shore = shore
        self.groups = width//(2*shore)
        self.offset = (index % 2)*(shore//2)
        self.scale = 1/math.sqrt(layers)
        self.write = nn.Linear(width, width, bias=False)
        self.router = nn.Linear(width, routes, bias=False)
        self.register_buffer("rates", torch.tensor([2.**-k for k in (0, 3, 7, 11, 15, 19)]))
        self.bias = nn.Parameter(torch.zeros(6, width))
        self.mix = nn.Parameter(torch.zeros(6, width))
        shape = (routes, self.groups, shore, shore)
        self.a = nn.Parameter(torch.randn(shape)/math.sqrt(shore))
        self.b = nn.Parameter(torch.randn(shape)/math.sqrt(shore))

    def coefficients(self, x):
        u = x * torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-6)
        rate = torch.sigmoid(u.unsqueeze(-2)+self.bias)*self.rates[:, None]
        return u, rate, self.write(u).tanh().unsqueeze(-2)

    def respond(self, x, u, prior, sweeps):
        trace = (prior*self.mix.softmax(0)).sum(-2)
        signal = u+trace
        score, index = self.router(signal).max(-1)
        gain = score.sigmoid()[..., None, None, None]
        layout = (*x.shape[:-1], self.groups, 2, self.shore)
        imag = signal.roll(self.offset, -1).reshape(layout)
        field = torch.stack((torch.ones_like(imag), imag), -1)
        memory = trace.roll(self.offset, -1).reshape(layout)
        # The reference gathers per token. Production must group by route instead.
        spins = settle(field, memory, self.a[index], self.b[index], gain, sweeps)
        return x + self.scale*spins[..., 1].reshape_as(x).roll(-self.offset, -1)

    def forward(self, x, state=None, sweeps=2):
        """Nonempty [batch,time,width] -> outputs and [batch,6,width] carry."""
        if x.ndim != 3 or not x.shape[1] or x.shape[-1] != self.width:
            raise ValueError("expected nonempty [batch,time,width]")
        if state is None:
            state = x.new_zeros(x.shape[0], 6, self.width)
        u, rate, content = self.coefficients(x)
        history = affineScan(1-rate, rate*content, state)
        prior = torch.cat((state[:, None], history[:, :-1]), 1)
        return self.respond(x, u, prior, sweeps), history[:, -1].clone()

    def step(self, x, state=None, sweeps=2):
        """Direct delta update, independent of the tree scan. Input [batch,width]."""
        if state is None:
            state = x.new_zeros(x.shape[0], 6, self.width)
        u, rate, content = self.coefficients(x)
        return self.respond(x, u, state, sweeps), state + rate*(content-state)
