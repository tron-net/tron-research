"""Corrective fast synapses: convex leaky overwrite per address row."""
import torch
from torch import Tensor

from mind import model as mind_model
from mind.model import previous
from .interfaces import Features, Memory, Mechanism, Bank, Read, Settings

LEAK = 0.9999
FLOOR = 1e-6
TICKS = 128


def advance(keep: Tensor, add: Tensor, initial: Tensor) -> Tensor:
    return mind_model.advance(keep, add, initial)


def _integrate(keep: Tensor, add: Tensor, initial: Tensor) -> Tensor:
    t = add.shape[0]
    if t == 0:
        return add
    if t <= TICKS:
        return advance(keep.expand_as(add), add, initial)
    chunks = []
    state = initial
    for start in range(0, t, TICKS):
        part = add[start:start + TICKS]
        chunk = advance(keep[start:start + TICKS].expand_as(part), part, state)
        chunks.append(chunk)
        state = chunk[-1]
    return torch.cat(chunks, dim=0)


def correct(address: Tensor, value: Tensor, rate: Tensor, initial: Tensor) -> Tensor:
    address = address.float()
    v = value.float()
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(FLOOR)
    g = rate.float().clamp(0.0, 1.0) * address
    keep = LEAK * (1.0 - g.unsqueeze(-1))
    add = g.unsqueeze(-1) * v.unsqueeze(-2)
    return _integrate(keep, add, initial.float())


class Delta(Mechanism):
    def __init__(self, c: Settings):
        super().__init__()
        self.c = c

    def forward(self, f: Features, state: Memory, bank: Bank | None = None) -> Read:
        state = {} if state is None else state
        address = f.address.float()
        write = f.write.float()
        value = f.value.float()
        rate = f.rate.float()
        t, b, v_dim = value.shape
        k_dim = write.shape[-1]
        device = value.device
        initial = state.get("fast")
        if initial is None:
            initial = torch.zeros((b, k_dim, v_dim), dtype=torch.float32, device=device)
        else:
            initial = initial.to(device=device, dtype=torch.float32)
        if t == 0:
            tail = {
                "fast": initial.detach().clone(memory_format=torch.contiguous_format)
            }
            stats = {
                "delta_mass": address.new_zeros(()),
                "delta_change": address.new_zeros(()),
            }
            return Read(value=value.new_zeros((0, b, v_dim)), tail=tail, stats=stats)

        history = correct(write, value, rate, initial)
        prior = previous(initial, history)
        read = (address.unsqueeze(-1) * prior).sum(-2)
        g = rate.clamp(0.0, 1.0) * write
        stats = {
            "delta_mass": g.detach().sum(),
            "delta_change": (history - prior).detach().abs().sum(),
        }
        tail = {
            "fast": history[-1].detach().clone(memory_format=torch.contiguous_format)
        }
        return Read(value=read, tail=tail, stats=stats)
