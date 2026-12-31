"""Sparse routed ticks and a competitive broadcast workspace."""
from contextlib import nullcontext

import torch
from torch import Tensor, nn

from slate.memory import rms
from .interfaces import Route, Settings


def _autocast(x: Tensor):
    if x.device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _count(x: Tensor, value: int) -> Tensor:
    return torch.full((), value, dtype=torch.long, device=x.device)


class Router(nn.Module):
    """Compact event sites before the shared MLP. Each token is independent."""

    def __init__(self, d: int):
        super().__init__()
        self.route = nn.Linear(d, 16)
        self.tick = nn.Sequential(
            nn.Linear(d // 8, d // 2), nn.SiLU(), nn.Linear(d // 2, d // 8)
        )
        self.force_repeat: bool | None = None

    def forward(self, x: Tensor, c: Settings) -> Route:
        t, b, d = x.shape
        with _autocast(x):
            logits = self.route(rms(x.float())).float()
        event, more = logits.chunk(2, -1)

        field = x.float().unflatten(-1, (8, -1))
        width = field.size(-1)
        k = 4 if c.sparse else 8
        extra = 2 if c.sparse else 0
        top_event, top_index = event.topk(k + extra, dim=-1)
        scores, ix = top_event[..., :k], top_index[..., :k]

        index = ix.unsqueeze(-1).expand(*ix.shape, width)
        active = field.gather(-2, index)
        with _autocast(active):
            step = self.tick(rms(active.float())).float()
        field = field.scatter_add(
            -2, index, scores.sigmoid().unsqueeze(-1) * step
        )

        cost = torch.zeros((), dtype=torch.float32, device=x.device)
        repeats = _count(x, 0)
        if c.adaptive:
            more_k = more.gather(-1, ix)
            selected_more, local = more_k.topk(2, dim=-1)
            selected = ix.gather(-1, local)
            if c.sparse:
                alternatives = top_index[..., k:k + 2]
                alt_event = top_event[..., k:k + 2]
                p = (selected_more - alt_event).sigmoid()
                repeat = p >= 0.5
                if self.force_repeat is not None:
                    repeat = torch.full_like(repeat, bool(self.force_repeat))
                chosen = torch.where(repeat, selected, alternatives)
                scale = torch.where(repeat, p, 1.0 - p)
                repeats = repeat.to(torch.long).sum().detach()
            else:
                p = selected_more.sigmoid()
                repeat = torch.ones_like(selected, dtype=torch.bool)
                chosen = selected
                scale = p
                repeats = repeat.to(torch.long).sum().detach()
            cost = p.mean()
            chosen_index = chosen.unsqueeze(-1).expand(*chosen.shape, width)
            rows = field.gather(-2, chosen_index)
            with _autocast(rows):
                delta = self.tick(rms(rows.float())).float()
            field = field.scatter_add(
                -2, chosen_index, scale.unsqueeze(-1) * delta
            )

        tokens = t * b
        visits = _count(x, tokens * (k + 2 * int(c.adaptive)))
        repeats = repeats.to(dtype=torch.long, device=x.device).detach()
        stats = {
            "visits": visits,
            "repeats": repeats,
            "active_sites": visits - repeats,
            "route_tokens": _count(x, tokens),
        }
        value = field.flatten(-2).to(x.dtype)
        return Route(value, cost, stats)


class Workspace(nn.Sequential):
    """Competitively pool eight proposal sites and broadcast a residual."""

    def __init__(self, d: int):
        h = 13 * d // 4
        super().__init__(nn.Linear(d, h), nn.SiLU(), nn.Linear(h, d))

    def forward(self, x: Tensor) -> Tensor:
        z = x.float().unflatten(-1, (8, -1))
        score = z.square().mean(-1)
        weight = score.softmax(-1)
        pool = (weight.unsqueeze(-1) * z).sum(-2)
        mixed = (z + pool.unsqueeze(-2)).flatten(-2)
        with _autocast(x):
            return super().forward(mixed)
