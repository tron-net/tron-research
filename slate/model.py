"""Slate, single-stream TBPTT tiles. The v2 oracle supplies the scan and weights."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as fn

from prototype.flux import FluxLayer, disk
from . import kernels
from .memory import Literal, Semantic, balance, rms


@dataclass(frozen=True)
class Config:
    width: int
    layers: int
    shore: int
    routes: int
    vocab: int = 16384
    codes: int = 512
    value: int = 128
    slots: int = 2**22
    ring: int = 2**21
    stride: int = 16
    readout: bool = True
    readoutStd: float = .35
    semanticWeight: float = .01
    auxScale: float = 1.
    literal: bool = True
    semantic: bool = True
    sweeps: int = 2
    fastScan: bool = True
    fastSettle: bool = True
    fastMemory: bool = True


sizes = {
    "tiny": Config(32, 2, 8, 4, 320, 4, 8, 128, 128, 4),
    "proxy": Config(512, 8, 128, 64),
    "small": Config(1024, 16, 256, 88),
    "large": Config(2048, 24, 256, 148),
}


def makeReadout(config):
    # Mixing channels breaks the aligned input/output dot product without
    # giving up the shared dictionary. After RMS, Var(logit) ≈ readoutStd².
    if not config.readout:
        return nn.Identity()
    layer = nn.Linear(config.width, config.width, bias=False)
    nn.init.normal_(layer.weight, std=config.readoutStd / config.width**.5)
    return layer


def copyGate(width):
    gate = nn.Linear(width, 1)
    nn.init.zeros_(gate.weight)
    nn.init.constant_(gate.bias, -3.)
    return gate


def scoreDistribution(logits, gate=None, candidates=None):
    logP = logits.float().log_softmax(-1)
    if gate is None:
        return logP
    hit = candidates[:, None] >= 0
    index = candidates.clamp_min(0)[:, None]
    logP = logP + torch.where(hit, fn.logsigmoid(-gate), 0.)
    old = logP.gather(1, index)
    mixed = torch.logaddexp(old, fn.logsigmoid(gate))
    return logP.scatter(1, index, torch.where(hit, mixed, old))


def scoreTargets(logits, targets, gate=None, successors=None, needWinner=True):
    """Avoid building and differentiating a second [T,V] copy distribution."""
    base = logits.float().log_softmax(-1)
    target = base.gather(1, targets[:, None]).flatten()
    if gate is None:
        return target, None
    hit = successors >= 0
    gate = gate.flatten()
    retain = torch.where(hit, fn.logsigmoid(-gate), 0.)
    inject = fn.logsigmoid(gate)
    mixed = target+retain
    result = torch.where(successors == targets, torch.logaddexp(mixed, inject), mixed)
    if not needWinner:
        return result, None
    with torch.no_grad():
        peak, winner = base.max(-1)
        other = base.gather(1, successors.clamp_min(0)[:, None]).flatten()
        boosted = torch.logaddexp(other+retain, inject)
        wins = (boosted > peak+retain) | ((boosted == peak+retain) & (successors < winner))
        prediction = torch.where(hit & wins, successors, winner)
    return result, prediction


def settle(field, a, b, target, source, spins, gain, fast):
    # [panel,group,shore,token,component]; concatenate both B right-hand sides.
    rhs = torch.cat((spins, spins*source[..., None]), -1)
    result = (b @ rhs.flatten(-2)).view_as(rhs)
    static = (a @ spins.flatten(-2)).view_as(spins)
    if fast and kernels.available(field):
        return kernels.Settlement.apply(field, static, result, target, gain)
    result = result.float()
    plain, weighted = result.chunk(2, -1)
    shift = plain*target[..., None] - weighted
    total = field + gain*(static.float() + torch.stack((-shift[..., 1], shift[..., 0]), -1))
    return disk(total), total


class Plane(FluxLayer):
    sweeps = 2
    fastScan = fastSettle = True

    def forward(self, x, start, reset=None):
        u, rate, content = self.coefficients(x)
        keep = 1-rate
        if reset is not None:
            keep = keep.masked_fill(reset[:, None, None], 0.)
        history = kernels.scan(keep, rate*content.float(), start, self.fastScan)
        prior = torch.cat((start[None], history[:-1]))
        trace = (prior*self.mix.softmax(0)).sum(1)
        if reset is not None:
            trace = trace.masked_fill(reset[:, None], 0.)
        signal = u + trace
        logits = self.router(signal).float()
        scores, routes = logits.max(-1)

        # Insert panelWidth-1 gaps between route runs. No overflow, host-side
        # histogram, or per-token expansion of both dense bond matrices.
        n, e = logits.shape
        panelWidth = 8 if n >= e*2 else 1
        panels = (n + (e-1)*(panelWidth-1) + panelWidth-1)//panelWidth
        order = routes.argsort(stable=True)
        positions = torch.arange(n, device=x.device) + routes[order]*(panelWidth-1)
        indices = torch.full((panels*panelWidth,), n, device=x.device, dtype=torch.long)
        indices[positions] = order
        rows = indices.view(panels, panelWidth).amin(1).clamp_max(n-1)
        chosen = routes[rows]
        # Cast once per bank, before replicating selected laws for panels.
        dtype = content.dtype if x.is_cuda and self.fastSettle else self.a.dtype
        a = self.a.to(dtype).index_select(0, chosen)
        b = self.b.to(dtype).index_select(0, chosen)
        indices = indices.clamp_max(n-1)

        def layout(tensor):
            grouped = tensor.roll(self.offset, -1)[indices]
            return grouped.view(panels, panelWidth, self.groups, 2, self.shore).permute(3, 0, 2, 4, 1)

        left, right = layout(signal)
        leftTrace, rightTrace = layout(trace)
        gain = scores[indices].sigmoid().view(panels, 1, 1, panelWidth, 1)
        leftField = torch.stack((torch.ones_like(left), left), -1)
        rightField = torch.stack((torch.ones_like(right), right), -1)
        rightSpin = disk(rightField)
        for _ in range(self.sweeps):
            leftSpin, _ = settle(leftField, a, b, leftTrace, rightTrace, rightSpin, gain, self.fastSettle)
            rightSpin, returnField = settle(rightField, a.mT, b.mT, rightTrace, leftTrace,
                                            leftSpin, gain, self.fastSettle)

        def restore(pair):
            packed = pair.permute(1, 4, 2, 0, 3).reshape(-1, self.width)
            return packed[positions][order.argsort()].roll(-self.offset, -1)

        spins = torch.stack((leftSpin, rightSpin))
        # The return field already includes the entire interaction term once.
        with torch.no_grad():
            work = (torch.stack((leftField, returnField))*spins).sum(-1)
            slack = (1-spins.square().sum(-1)).clamp_min(0).sqrt()
            energy = -restore(work + .25*slack).mean()
        output = x + self.scale*restore(spins[..., 1])
        return output, history[-1].detach().clone(), trace, logits, energy


class Slate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.width
        self.lexicon = nn.Parameter(torch.randn(config.vocab, d)/d**.5)
        self.planes = nn.ModuleList(Plane(d, config.shore, config.routes, config.layers, i)
                                    for i in range(config.layers))
        self.literal = Literal(config)
        self.semantic = Semantic(config)
        self.copy = nn.Linear(d, 1)
        nn.init.zeros_(self.copy.weight)
        nn.init.constant_(self.copy.bias, -3)
        self.monitor = nn.Linear(d, config.routes + 1)
        self.readout = makeReadout(config)
        self.scoreTargets = scoreTargets
        for plane in self.planes:
            plane.sweeps = config.sweeps
            plane.fastScan = config.fastScan
            plane.fastSettle = config.fastSettle

    def newState(self):
        cfg = self.config
        device = self.lexicon.device
        return dict(position=0, phase=0,
                    traces=torch.zeros(cfg.layers, 6, cfg.width, device=device),
                    partial=torch.zeros(cfg.width, device=device),
                    banks=torch.full((3*cfg.slots,), -1, dtype=torch.long, device=device),
                    anchors=torch.full((15,), -1, dtype=torch.long, device=device),
                    ring=torch.zeros(cfg.ring, dtype=torch.int16, device=device),
                    values=torch.zeros(cfg.codes**2, cfg.value+32, dtype=torch.float16, device=device),
                    valid=torch.zeros(cfg.codes**2, dtype=torch.bool, device=device))

    @staticmethod
    def newDocument(state):
        """Explicit linked-document mode only. Independent documents use newState."""
        state["position"] = state["phase"] = 0
        for key in ("traces", "partial", "ring"):
            state[key].zero_()
        for key in ("banks", "anchors"):
            state[key].fill_(-1)

    def forward(self, ids, state=None, targets=None, lastOnly=False, layout=None, targetOnly=False):
        cfg = self.config
        if layout is None:
            state = self.newState() if state is None else state
            traces, reset = state["traces"], None
        else:
            if state is not None:
                raise ValueError("independent packs cannot take stream state")
            traces = self.lexicon.new_zeros(cfg.layers, 6, cfg.width)
            reset = layout.pos == 0
        successors = self.literal(ids, state, layout) if cfg.literal else torch.full_like(ids, -1)
        x = self.lexicon[ids]
        zero = x.new_zeros(())
        components = dict(queryBalance=zero, keyBalance=zero, alignment=zero,
                          reconstruction=zero, confidenceLoss=zero, futureLoss=zero)
        semanticHits = accepted = zero
        carries, energies, loads, usage = [], [], [], []
        for i, layer in enumerate(self.planes):
            x, carry, trace, logits, energy = layer(x, traces[i], reset)
            carries.append(carry)
            energies.append(energy)
            loads.append(balance(logits))
            routes = logits.argmax(-1)
            usage.append(fn.one_hot(routes, self.config.routes).float().mean(0))
            if cfg.semantic and i+1 == len(self.planes)//2:
                x, _, semanticHits, accepted = self.semantic(x, trace, ids, state, components, layout)
        traces = torch.stack(carries)
        if state is not None:
            state["traces"] = traces
        components["routeBalance"] = .01*torch.stack(loads).mean()
        if lastOnly:
            x, successors = x[-1:], successors[-1:]
        y = rms(x)
        logits = fn.linear(self.readout(y), self.lexicon)
        gate = self.copy(y).float()
        hit = successors[:, None] >= 0
        if targetOnly:
            logP, winner = self.scoreTargets(logits, targets, gate, successors)
        else:
            base = logits.float().log_softmax(-1)
            index = successors.clamp_min(0)[:, None]
            logP = base + torch.where(hit, fn.logsigmoid(-gate), 0.)
            boosted = torch.logaddexp(logP.gather(1, index), fn.logsigmoid(gate))
            logP = logP.scatter(1, index, torch.where(hit, boosted, logP.gather(1, index)))
        stats = dict(energy=torch.stack(energies).mean(), routing=torch.stack(usage),
                     stateNorm=traces.norm(), literalHits=hit.float().mean(),
                     semanticHits=semanticHits, semanticAccepted=accepted, candidate=successors)
        if targets is not None:
            predictions = self.monitor(y.detach()).float()
            correct = ((winner if targetOnly else logP.argmax(-1)) == targets).float()
            confidence = predictions[:, 0]
            components["confidenceLoss"] = .01*fn.binary_cross_entropy_with_logits(confidence, correct)
            stats["brier"] = (confidence.detach().sigmoid()-correct).square().mean()
            if len(ids) > 1:
                future = predictions[:-1, 1:]
                active = torch.ones_like(routes[1:], dtype=torch.bool) if reset is None else ~reset[1:]
                count = active.sum().clamp_min(1)
                errors = fn.cross_entropy(future, routes[1:], reduction="none")
                components["futureLoss"] = .01*(errors*active).sum()/count
                stats["routeAccuracy"] = ((future.argmax(-1) == routes[1:]) & active).sum()/count
        components = {key: value*cfg.auxScale for key, value in components.items()}
        aux = sum(components.values())
        stats.update({key: value.detach() for key, value in components.items()})
        return logP, state, aux, stats
