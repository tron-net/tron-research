"""Protected slow replay at logical block boundaries."""
import torch

from mind.model import advance, previous

from .interfaces import Bank, Features, Memory, Mechanism, Read, Settings
from .model import winner

_CHUNK = 128


def _integrate(keep: torch.Tensor, add: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    """Affine scan in calls of at most 128 ticks, preserving gradients."""
    pieces = []
    carry = initial
    for start in range(0, add.shape[0], _CHUNK):
        stop = start + _CHUNK
        piece = advance(
            keep[start:stop].expand_as(add[start:stop]),
            add[start:stop],
            carry,
        )
        pieces.append(piece)
        carry = piece[-1]
    return torch.cat(pieces, 0)


class Sleep(Mechanism):
    def __init__(self, c: Settings):
        super().__init__()
        self.c = c
        self.protection = 1.0

    def forward(self, f: Features, state: Memory, bank: Bank | None = None) -> Read:
        if bank is None:
            raise ValueError("Sleep requires a Bank")
        b = f.value.shape[1]
        device = f.value.device
        address = f.address.to(device=device, dtype=torch.float32)
        slots = bank.slots.to(device=device, dtype=torch.float32)
        stamp = bank.stamp.to(device=device, dtype=torch.int64)
        now = bank.now.to(device=device, dtype=torch.int64)

        _, values, _, salience = slots.split([8, 16, 16, 1], dim=-1)
        valid = stamp > 0
        valid_f = valid.to(torch.float32)
        priority = salience.squeeze(-1) * valid_f
        scores = priority.masked_fill(~valid, -1e6)
        boundary = ((now - 1) % 16 == 0).to(torch.float32)
        replay = winner(scores) * valid_f * boundary

        memory = {} if state is None else state
        zero_i = f.value.new_zeros(b, 16, dtype=torch.float32)
        zero_s = f.value.new_zeros(b, 16, 16, dtype=torch.float32)
        initial_i = memory.get("importance", zero_i).to(device=device, dtype=torch.float32)
        initial_s = memory.get("slow", zero_s).to(device=device, dtype=torch.float32)

        history_i = _integrate(
            torch.full_like(priority, 0.999), replay * priority, initial_i
        )
        prior_i = previous(initial_i, history_i)

        gain = 0.25 * replay / (1 + self.protection * prior_i)
        history_s = _integrate(
            (1 - gain).unsqueeze(-1).expand_as(values),
            gain.unsqueeze(-1) * values,
            initial_s,
        )
        prior_s = previous(initial_s, history_s)

        value = (address.unsqueeze(-1) * prior_s).sum(dim=-2)
        tail = {
            "importance": history_i[-1].detach().contiguous().clone(),
            "slow": history_s[-1].detach().contiguous().clone(),
        }
        stats = {
            "replays": replay.detach().sum(),
            "slow_change": (history_s.detach() - prior_s.detach()).abs().sum(),
            "protected_mass": (replay.detach() * prior_i.detach()).sum(),
        }
        return Read(value=value, tail=tail, stats=stats)
