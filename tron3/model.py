"""Causal time-major Tron. All mutable synapses belong to a stream."""

from dataclasses import dataclass
import importlib
import torch
from torch import nn
from torch.nn import functional as F
from mind.model import Config, TronChat, advance, previous, rms

SWITCHES = (
    "delta",
    "episodes",
    "modulation",
    "sleep",
    "adaptive",
    "sparse",
    "workspace",
)


@dataclass
class Settings(Config):
    delta: bool = True
    episodes: bool = True
    modulation: bool = True
    sleep: bool = True
    adaptive: bool = True
    sparse: bool = True
    workspace: bool = True


def winner(scores):
    p = (4 * scores).softmax(-1)
    hard = torch.zeros_like(p).scatter_(-1, p.argmax(-1, keepdim=True), 1.0)
    return hard + (p - p.detach())


def correct(address, value, rate, initial):
    from .delta import correct as delta_correct
    return delta_correct(address, value, rate, initial)


def _registry(name):
    from .interfaces import REGISTRY
    module, attribute = REGISTRY[name].rsplit(".", 1)
    return getattr(importlib.import_module(module), attribute)


class Synapses(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.project = nn.Linear(c.width, 56)
        self.read = nn.Linear(64, c.width, bias=False)
        self.delta = _registry("delta")(c)
        self.episodes = _registry("episodes")(c)
        self.modulation = _registry("modulation")(c)
        self.sleep = _registry("sleep")(c)
        self.stats = {}
        self.forecast_loss = None

    def forward(self, x, state, reward):
        from .interfaces import Features
        c = self.c
        memory = {} if state is None else state
        outputs = []
        stats = {}
        numerator = x.new_zeros((), dtype=torch.float32)
        count = x.new_zeros((), dtype=torch.float32)
        for start in range(0, x.shape[0], 128):
            part = x[start:start + 128]
            t, b, _ = part.shape
            raw, key, value, pred = self.project(rms(part)).float().split([16, 8, 16, 16], -1)
            address = winner(raw)
            key = F.normalize(key, dim=-1, eps=1e-6)
            value = value.tanh()
            forecast = pred.tanh()
            def prior(name, data):
                initial = memory.get(name)
                if initial is None:
                    initial = data.new_zeros((b, data.shape[-1]))
                return previous(initial, data)
            write = prior("address", address)
            lag = prior("key", key)
            old_forecast = prior("forecast", forecast)
            error = value - old_forecast
            surprise = error.square().mean(-1, keepdim=True)
            novelty = 1 - (key * lag).sum(-1, keepdim=True)
            rate = (pred[..., :1] + surprise).sigmoid()
            salience = (pred[..., 1:2] + novelty + surprise - 1.25).sigmoid()
            features = Features(address, write, key, lag, value, error, rate, salience,
                                None if reward is None else reward[start:start + t])
            if c.modulation:
                valid = write.detach().sum(-1)
                numerator = numerator + ((old_forecast - value.detach()).square().mean(-1) * valid).sum()
                count = count + valid.sum()
            zero = torch.zeros_like(value)
            reads = [zero, zero, zero, zero]
            tail = {}
            def collect(index, result):
                reads[index] = result.value
                tail.update(result.tail)
                for name, value in result.stats.items():
                    stats[name] = stats.get(name, value.new_zeros(())) + value.detach()
            if c.delta:
                collect(0, self.delta(features, memory))
            bank = None
            if c.episodes or c.sleep:
                result = self.episodes(features, memory)
                collect(1, result)
                bank = result.bank
            if c.modulation:
                collect(2, self.modulation(features, memory))
            if c.sleep:
                collect(3, self.sleep(features, memory, bank))
            tail.update(address=address[-1].detach().clone().contiguous(),
                        key=key[-1].detach().clone().contiguous(),
                        forecast=forecast[-1].detach().clone().contiguous())
            memory = tail
            outputs.append(part + self.read(torch.cat(reads, -1)))
        self.stats = stats
        self.forecast_loss = numerator / count.clamp_min(1)
        return torch.cat(outputs, 0), memory


class Router(nn.Module):
    """Compact event sites before the shared MLP. Each token is independent."""

    def __init__(self, d):
        super().__init__()
        self.route = nn.Linear(d, 16)
        self.tick = nn.Sequential(
            nn.Linear(d // 8, d // 2), nn.SiLU(), nn.Linear(d // 2, d // 8)
        )

    def forward(self, x, c):
        event, more = self.route(rms(x)).float().chunk(2, -1)
        field = x.unflatten(-1, (8, -1))
        k = 4 if c.sparse else 8
        scores, ix = event.topk(k)
        index = ix.unsqueeze(-1).expand(*ix.shape, field.size(-1))
        active = field.gather(-2, index)
        active = active + scores.sigmoid().unsqueeze(-1) * self.tick(rms(active))
        cost = x.new_zeros(())
        if c.adaptive:
            p = more.gather(-1, ix).sigmoid()
            gain, idx = p.topk(2)
            idx = idx.unsqueeze(-1).expand(*idx.shape, field.size(-1))
            extra = self.tick(rms(active.gather(-2, idx)))
            active = active.scatter_add(-2, idx, gain.unsqueeze(-1) * extra)
            cost = p.mean()
        return field.scatter(-2, index, active).flatten(-2), cost


class Tron3(TronChat):
    def __init__(self, c):
        super().__init__(c)
        del self.halt
        self.columns = Synapses(c)
        self.router = _registry("adaptive")(c.width)
        self.workspace = _registry("workspace")(c.width)

    def forward(self, ids, state=None, reward=None):
        c = self.cfg
        x = self.embedding(ids) * c.width**0.5
        layers, memory = state if state is not None else ([None] * c.layers, None)
        carry = []
        for i, plane in enumerate(self.planes):
            x, tail = plane(x, layers[i])
            carry.append(tail)
            if i == (c.layers - 1) // 2:
                x, memory = self.columns(x, memory, reward)
                x = self.logic(x.flatten(0, 1)).view_as(x)
                route = self.router(x, c)
                x, self.cost = route.value, route.cost
                self.forecast_loss = self.columns.forecast_loss
                self.stats = dict(self.columns.stats)
                self.stats.update(route.stats)
                for name in ("delta_mass", "admissions", "modulation_abs",
                             "plastic_change", "replays", "slow_change", "visits",
                             "repeats", "active_sites", "route_tokens"):
                    self.stats.setdefault(name, x.new_zeros(()).detach())
                if c.workspace:
                    x = x + self.workspace(rms(x)) / c.layers**0.5
        return self.logits(x), (carry, memory)

    def flops(self):
        # Same R11 dense matmul convention. Scans and pointwise reductions excluded.
        def macs(module):
            return sum(
                m.weight.numel() for m in module.modules() if isinstance(m, nn.Linear)
            )

        c = self.cfg
        visits = (4 if c.sparse else 8) + 2 * int(c.adaptive)
        return 6 * (
            c.width * c.vocab
            + macs(self.output)
            + macs(self.planes)
            + 4 * macs(self.logic)
            + macs(self.columns)
            + macs(self.router.route)
            + visits * macs(self.router.tick)
            + c.workspace * macs(self.workspace)
        )
