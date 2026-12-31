"""Round 14. Only the caller owns recurrent state, including during training."""
import torch
from torch import nn
from torch.nn import functional as F

from mind.model import advance, previous, rms
from .model import Tron3, winner


class Bindings(nn.Module):
    """Two independently addressed banks of successor associations."""

    def __init__(self, width):
        super().__init__()
        self.encode = nn.Linear(width, 2 * 32 + 32 + 8 + 32 + 4)
        self.salience = nn.Linear(6, 2)
        self.decode = nn.Linear(64, width, bias=False)
        self.cut = ""

    def forward(self, x, state):
        _, b, _ = x.shape
        addresses, value, tag, forecast, gates = self.encode(rms(x)).float().split(
            [64, 32, 8, 32, 4], -1)
        address = winner(addresses.unflatten(-1, (2, 32)))
        value = value.tanh()
        tag = F.normalize(tag, dim=-1)
        # A cue can prime recording of its successor or request a read.
        if state is None:
            state = (x.new_zeros(b, 2, 32), x.new_zeros(b, 8), x.new_zeros(b, 32),
                     x.new_zeros(b, 4), x.new_zeros(b, 2), x.new_zeros(b, 32, 72))
        a0, t0, f0, g0, p0, bank = state
        lag = previous(a0, address)
        key = previous(t0, tag)
        prior = previous(g0, gates)
        prime = previous(p0, prior[..., :2])
        error = value - previous(f0, forecast.tanh())
        surprise = error.square().mean(-1, keepdim=True)
        novelty = 1 - (tag * key).sum(-1, keepdim=True)
        features = torch.cat((prime, prior[..., :2], surprise, novelty), -1)
        strength = self.salience(features).float() + prime
        beta, admit = (strength - 1).sigmoid().unbind(-1)
        hard = (admit > .5).float() + (admit - admit.detach())
        # W <- W + beta e_i (v - W_i); episodic admissions replace a whole record.
        fast, slot = lag.unbind(-2)
        g = (fast * beta[..., None]).unsqueeze(-1)
        h = (slot * hard[..., None]).unsqueeze(-1)
        record = torch.cat((value, key), -1)
        add = torch.cat((g * value.unsqueeze(-2), h * record.unsqueeze(-2)), -1)
        keep = torch.cat(((1-g).expand(*g.shape[:-1], 32),
                          (1-h).expand(*h.shape[:-1], 40)), -1)
        history = advance(keep, add, bank) if len(x) > 1 else keep * bank + add
        before = previous(bank, history)
        q, s = address.unbind(-2)
        fast_read = (q.unsqueeze(-1) * before[..., :32]).sum(-2)
        item = (s.unsqueeze(-1) * before[..., 32:]).sum(-2)
        match = (tag * item[..., 32:]).sum(-1, keepdim=True)
        episode = item[..., :32] * (8 * (match - .5)).sigmoid()
        read = (prior[..., 2:] + gates[..., 2:]).sigmoid()
        if self.cut == "gates":
            read = torch.ones_like(read)
        if self.cut in ("delta", "both"):
            fast_read = torch.zeros_like(fast_read)
        if self.cut in ("slots", "both"):
            episode = torch.zeros_like(episode)
        mixed = torch.cat((fast_read * read[..., :1], episode * read[..., 1:]), -1)
        tail = (address[-1], tag[-1], forecast[-1].tanh(), gates[-1],
                prior[-1, :, :2], history[-1])
        self.loss = (value.detach() - previous(f0, forecast.tanh())).square().mean()
        self.activity = torch.stack((beta.mean(), hard.mean(), read.mean())).detach()
        return self.decode(mixed).float(), tuple(v.clone() for v in tail)


class Reader(Tron3):
    # Supports selecting supervised positions before the expensive tied head.
    supports_score_positions = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.columns = Bindings(cfg.width)

    def forward(self, ids, state=None, *, score_positions=None):
        c = self.cfg
        layers, bank = state if state is not None else ([None] * c.layers, None)
        x = self.embedding(ids) * c.width**.5
        recall, bank = self.columns(x, bank)
        carry = []
        for i, plane in enumerate(self.planes):
            x, tail = plane(x, layers[i])
            carry.append(tail)
            if i == (c.layers - 1) // 2:
                x = self.logic((x + recall).flatten(0, 1)).view_as(x)
                route = self.router(x, c)
                self.repeats = route.stats["repeats"]
                x = route.value
                if c.workspace:
                    x = x + self.workspace(rms(x)) / c.layers**.5
        if score_positions is not None:
            # Flat time-major positions. This changes only the output head;
            # every token still updates the recurrent and plastic states.
            if score_positions.ndim != 1 or score_positions.dtype != torch.long:
                raise ValueError("score_positions must be a 1-D long tensor")
            indices = score_positions.to(x.device, non_blocking=True)
            x = x.flatten(0, 1).index_select(0, indices)
            recall = recall.flatten(0, 1).index_select(0, indices)
        out = rms(self.output(rms(x)).float()) + recall
        return F.linear(out, self.embedding.weight), (carry, bank)


class Profiles:
    """Single-writer in-process sessions. Never expose a mutable state handle."""

    def __init__(self, model):
        self._model = model.eval()
        self._sessions = {}

    @torch.inference_mode()
    def feed(self, user, ids):
        if type(user) is not str or not user or ids.ndim != 2 or ids.size(1) != 1:
            raise ValueError("expected one named stream")
        scores, state = self._model(ids, self._sessions.get(user))
        self._sessions[user] = state
        return scores.clone()

    def forget(self, user):
        self._sessions.pop(user, None)
