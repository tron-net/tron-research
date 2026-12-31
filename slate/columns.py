"""Direct successor memory indexed by four learned lexical codes."""

import torch
from torch import nn

from .memory import rms


def recall(keys, values, packed):
    """Read the two preceding owners' successors in each column.

    A row owns the payload one row later. The last row of a stream is
    pending until the next call. Retain two owners per address, including
    pending ones, with their successors stored explicitly across calls.
    """
    rows = torch.arange(len(keys), device=keys.device)[:, None]
    order = keys.argsort(dim=0, stable=True)
    sortedKeys = keys.gather(0, order)
    rank = torch.empty_like(order).scatter_(0, order, rows.expand_as(order))
    heads = torch.arange(keys.size(1), device=keys.device)
    reads = []
    for distance in (1, 2):
        prior = (rank-distance).clamp_min(0)
        match = (rank >= distance) & (sortedKeys.gather(0, prior) == keys)
        owner = order.gather(0, prior)
        reads.append((values[owner, heads]*match[..., None], match))
    if packed:
        return reads, None
    # Compact independently per head, retaining chronological order within
    # each address. The sentinel at the end is the pending write.
    later = sortedKeys.gather(0, (rank+2).clamp_max(len(keys)-1))
    keep = (keys >= 0) & ((rank+2 >= len(keys)) | (later != keys))
    count = keep.sum(0).max().item()
    select = torch.where(keep, rows, -1).sort(dim=0).values[-count:]
    carry = (keys.gather(0, select.clamp_min(0)).masked_fill(select < 0, -1),
             values[select.clamp_min(0), heads].detach())
    return reads, carry


class MemoryColumns(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.width//4
        bits = 3 if cfg.width == 32 else 8
        self.address = nn.Linear(width, bits, bias=False)
        self.write = nn.Linear(width, width, bias=False)
        self.read = nn.Linear(width, width, bias=False)
        self.root = nn.Parameter(torch.ones(4, width))
        self.drift = nn.Parameter(torch.zeros(4, width))
        self.release = nn.Parameter(torch.full((4, width), .05))
        self.register_buffer("place", 2**torch.arange(bits))

    def forward(self, x, lexical, layout, carry):
        # Lexical addresses are stable across contexts. Train the bit planes
        # through contact confidence, never through the integer lookup.
        logits = self.address(rms(lexical).view(len(x), 4, -1)).float()
        keys = ((logits > 0).long()*self.place).sum(-1)
        contact = logits.abs().mean(-1, keepdim=True).sigmoid()
        u = rms(x).view(len(x), 4, -1)
        payload = self.write(u).float()
        if layout is not None:
            keys = keys + layout.doc[:, None]*(1 << len(self.place))
        if carry is not None:
            oldKeys, oldValues = carry
            keys = torch.cat((oldKeys, keys))
            # The previous pending owner receives this tile's first payload.
            payload = torch.cat((oldValues[:-1], payload))
        else:
            payload = payload[1:]
        values = torch.cat((payload, torch.zeros_like(u[:1])))
        reads, carry = recall(keys, values, layout is not None)
        (latest, _), (older, valid) = reads
        latest = latest[-len(x):]
        delta = (latest-older[-len(x):]).abs()*valid[-len(x):, :, None]
        gate = (self.root*u - torch.nn.functional.softplus(self.drift)*delta).sigmoid()
        output = self.read(contact*gate*latest)
        return x + (self.release*output).flatten(1), carry


def columnCost(width):
    bits = 3 if width == 32 else 8
    # Address, write, read, two RMS, bit confidence, drift and release.
    return 3*(2*width*(bits + 2*(width//4)) + 32*width + 16*bits)
