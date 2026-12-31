"""Round 20's bounded, two-hop, lane-local differentiable graph."""
from __future__ import annotations

import torch
from torch import nn
from mind.model import rms
from .model import winner


def initial_graph(batch, device):
    return {
        "adjacency": torch.eye(64, device=device, dtype=torch.float32).expand(batch, -1, -1).clone(),
        "values": torch.zeros(batch, 64, 32, device=device, dtype=torch.float32),
        "phase": torch.zeros(batch, dtype=torch.long, device=device),
    }


def graph_step(adjacency, values, subject, source, operation, literal, active=None):
    """Read before replacing a selected row. One-hot selections may carry gradients."""
    # Matmul is explicitly fp32 even under outer bf16 autocast.
    with torch.autocast(device_type=adjacency.device.type, enabled=False):
        a, v = adjacency.float(), values.float()
        q, p, op, literal = (x.float() for x in (subject, source, operation, literal))
        read_q = torch.bmm(torch.bmm(torch.bmm(q[:, None], a), a), v).squeeze(1)
        read_p = torch.bmm(torch.bmm(torch.bmm(p[:, None], a), a), v).squeeze(1)
        old_a = torch.bmm(q[:, None], a).squeeze(1)
        old_v = torch.bmm(q[:, None], v).squeeze(1)
        row_a = op[:, 0:1]*old_a + op[:, 1:2]*q + op[:, 2:3]*p + op[:, 3:4]*q
        row_v = op[:, 0:1]*old_v + op[:, 1:2]*literal + op[:, 3:4]*read_p
        mask = q if active is None else q * active.float()[:, None]
        a = a * (1-mask[..., None]) + mask[..., None]*row_a[:, None]
        v = v * (1-mask[..., None]) + mask[..., None]*row_v[:, None]
        if active is not None:
            read_q = read_q * active.float()[:, None]
        return read_q, a, v


class Graph20(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project = nn.Linear(width, 164)
        self.read = nn.Linear(32, width, bias=False)
        self.stats = {}

    def forward(self, x, state=None, *, enabled=True, force_copies=False):
        t, b, _ = x.shape
        if state is None:
            state = initial_graph(b, x.device)
        a, v, phase = state['adjacency'], state['values'], state['phase']
        pieces = []
        counts = torch.zeros(4, device=x.device)
        unique = torch.zeros(b, 64, device=x.device)
        reads = x.new_zeros((), dtype=torch.float32)
        ticks = 0
        # Calls may have independently phased lanes. Only project positions at which a lane ticks.
        tick_positions = set()
        if enabled:
            for lane_phase in phase.detach().cpu().tolist():
                tick_positions.update(range((31 - lane_phase) % 32, t, 32))
        for i in range(t):
            active = (phase + i + 1).remainder(32).eq(0)
            if i in tick_positions:
                q, p, op, literal = self.project(rms(x[i])).float().split((64, 64, 4, 32), -1)
                q, p, op = winner(q), winner(p), winner(op)
                if force_copies:
                    op = torch.stack((op[:, 0], op[:, 1], torch.zeros_like(op[:, 2]), op[:, 3]+op[:, 2]), -1)
                out, a, v = graph_step(a, v, q, p, op, literal.tanh(), active)
                pieces.append(self.read(out).float())
                counts = counts + (op.detach() * active[:, None]).sum(0)
                unique = torch.maximum(unique, q.detach() * active[:, None])
                reads = reads + out.detach().norm(dim=-1).sum()
                ticks += int(active.sum())
            else:
                pieces.append(x[i].new_zeros(b, x.shape[-1], dtype=torch.float32))
        self.stats = {"ticks": ticks, "operations": counts, "unique_subjects": unique.sum(), "read_norm": reads}
        return x + torch.stack(pieces), {"adjacency": a, "values": v, "phase": (phase+t).remainder(32)}
