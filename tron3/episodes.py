"""Linked episodic slots with similarity and age retrieval."""
import torch

from mind.model import advance, previous
from .interfaces import Bank, Features, Memory, Mechanism, Read, Settings
from .model import winner


class Episodes(Mechanism):
    def __init__(self, c: Settings):
        super().__init__()
        self.c = c
        self.link_scale = 0.25

    def forward(self, f: Features, state: Memory, bank: Bank | None = None) -> Read:
        state = {} if state is None else state
        value = f.value.float()
        t, b, _ = value.shape
        device = value.device

        write = f.write.float()
        key = f.key.float()
        lag = f.lag.float()
        p = f.salience.float()

        def initial_float(name, *shape):
            x = state.get(name)
            if x is None:
                return value.new_zeros(*shape)
            return x.to(device=device, dtype=torch.float32)

        def initial_int(name, *shape):
            x = state.get(name)
            if x is None:
                return torch.zeros(*shape, dtype=torch.int64, device=device)
            return x.to(device=device, dtype=torch.int64)

        last0 = initial_float("last", b, 16)
        slots0 = initial_float("slots", b, 16, 41)
        stamp0 = initial_int("stamp", b, 16)
        clock0 = initial_int("clock", b, 1)

        h = (p > 0.5).to(p.dtype) + (p - p.detach())
        fire = h * write.sum(-1, keepdim=True)
        last_hist = advance((1 - fire).expand_as(value), fire * value, last0)
        prior_last = previous(last0, last_hist)

        record = torch.cat((lag, value, prior_last, p), dim=-1)
        g = h * write  # [T, B, 16], one gate per slot.
        gate = g.unsqueeze(-1)
        add_slots = gate * record.unsqueeze(-2)
        slots_hist = advance((1 - gate).expand_as(add_slots), add_slots, slots0)
        prior_slots = previous(slots0, slots_hist)

        now = clock0 + torch.arange(
            1, t + 1, device=device, dtype=torch.int64
        ).view(t, 1, 1)
        candidates = torch.where(
            g.detach() > 0,
            now,
            torch.zeros_like(g, dtype=torch.int64),
        )
        stamp_hist = torch.cummax(candidates, dim=0).values
        stamp_hist = torch.maximum(stamp_hist, stamp0.unsqueeze(0))
        prior_stamp = previous(stamp0, stamp_hist)

        valid_bool = prior_stamp > 0
        valid = valid_bool.to(value.dtype)
        keys = prior_slots[..., :8]
        values = prior_slots[..., 8:24]
        links = prior_slots[..., 24:40]
        age = (now - prior_stamp).to(value.dtype)
        scores = (key.unsqueeze(-2) * keys).sum(-1) - 0.001 * age
        scores = torch.where(valid_bool, scores, torch.full_like(scores, -1e6))
        if self.c.episodes:
            pick = winner(scores) * valid
            read = (pick.unsqueeze(-1) * (values + self.link_scale * links)).sum(-2)
        else:
            read = value.new_zeros(t, b, 16)

        tail = {
            "last": last_hist[-1].detach().clone().contiguous(),
            "slots": slots_hist[-1].detach().clone().contiguous(),
            "stamp": stamp_hist[-1].detach().clone().contiguous(),
            "clock": (clock0 + t).detach().clone().contiguous(),
        }
        stats = {
            "admissions": g.detach().sum(),
            "collisions": (g.detach() * valid).sum(),
            "occupied": valid.detach().sum(),
        }
        return Read(
            value=read,
            tail=tail,
            stats=stats,
            bank=Bank(slots=prior_slots, stamp=prior_stamp, now=now),
        )
