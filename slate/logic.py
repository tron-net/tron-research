"""Reciprocal, symbol-driven settlement within one token."""

import torch
from torch import nn

from .memory import rms


def settle(anchor, bonds, sweeps=2):
    """Exact even/odd coordinate minima with positive edge conductances."""
    a, b, c, d = anchor.unbind(1)
    ab, bc, cd = bonds.unbind(1)
    y, w = b, d
    for _ in range(sweeps):
        x = (a + ab*y)/(1 + ab)
        z = (c + bc*y + cd*w)/(1 + bc + cd)
        y = (b + ab*x + bc*z)/(1 + ab + bc)
        w = (d + cd*z)/(1 + cd)
    return torch.stack((x, y, z, w), 1)


class LogicStack(nn.Module):
    """Four planes share a symbol encoder and decoder across depths."""

    def __init__(self, cfg):
        super().__init__()
        width = cfg.width//4
        self.sites = cfg.rows*cfg.cols
        self.encode = nn.Linear(width, width, bias=False)
        self.decode = nn.Linear(width, width, bias=False)
        self.threshold = nn.Parameter(torch.zeros(4, width))
        self.root = nn.Parameter(torch.zeros(3, width))
        self.release = nn.Parameter(torch.full((4, width), .05))

    def forward(self, x):
        drive = self.encode(rms(x).view(len(x), 4, -1)).float()
        logits = (drive-self.threshold).view(len(x), 4, self.sites, -1)
        # One symbol per site. Independent sigmoid surrogate for the hard winner.
        soft = logits.sigmoid()
        winner = torch.zeros_like(soft).scatter_(-1, logits.argmax(-1, keepdim=True), 1.)
        symbol = (winner + (soft-soft.detach())).flatten(2)
        anchor = drive + symbol
        bonds = (self.root + drive[:, :-1]*drive[:, 1:]).sigmoid()
        field = settle(anchor, bonds)
        return x + (self.release*self.decode(field)).flatten(1)


def logicCost(width):
    # Two shared projections on all four planes. Forward estimates per lane
    # for normalization, symbol, bonds, two alternating sweeps and release.
    return 3*(4*width*(width//4) + 40*width)
