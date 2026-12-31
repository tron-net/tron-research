"""Event specialist using Tron's affine register and corrective synapse scans."""
import torch
from torch import nn

from mind.model import advance, previous


class EventTron(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(17, 84, bias=False), nn.GELU(),
                                    nn.Linear(84, 128, bias=False))
        self.decode = nn.Linear(64, 8, bias=False)

    def forward(self, x, state=None, cut=""):
        # Categorical sensor lines double as sparse addresses. No task ID,
        # update mask or query flag. Learn per-coordinate write strengths.
        drive, clock, value, beta = self.encode(x).chunk(4, -1)
        addr = x[..., :8, None]
        if state is None:
            state = x.new_zeros(x.size(1), 32), x.new_zeros(x.size(1), 8, 32)
        reg, bank = state
        gate = clock.sigmoid()
        trace = advance(1 - gate, gate * drive.tanh(), reg)
        gain = addr * beta.sigmoid().unsqueeze(-2)
        if cut == "no_bank":
            gain = gain * 0
        keep = torch.ones_like(gain) if cut == "additive" else 1 - gain
        rows = advance(keep, gain * value.tanh().unsqueeze(-2), bank)
        read = (addr * previous(bank, rows)).sum(-2)
        logits = self.decode(torch.cat((trace, read), -1))
        return logits, (trace[-1].clone(), rows[-1].clone())
