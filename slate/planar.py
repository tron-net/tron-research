"""Slate v4: token-local sparse spatial transport and segmented field scans."""

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as fn

from .banks import bankRead
from .columns import MemoryColumns
from .duet import duetRead
from .fields import bridgeRead, coefficients, delayMix, transmit
from .imprint import Imprint
from .kernels import scan
from .logic import LogicStack
from .memory import Literal, rms
from .model import copyGate, makeReadout, scoreDistribution, scoreTargets
from .objective import FieldObjective, fieldLoss, recentLoss
from .pulse import pulseLinear, pulseOrder, pulseTile
from .rootLock import rootRead


duetModes = ("duet", "duetLinear", "duetPrior")
compactModes = ("bank", "latch", *duetModes)
eventModes = ("pulseBlocks", "rootLock", "pulseResonance", "pulseClasp")


def claspWidth(cfg):
    return 16 if cfg.width == 32 else 64


def claspRead(drive, initial, reset):
    """Two positive contacts strike a lane; even weak strikes erase the old payload."""
    contact, confirm, value, read = drive.float().chunk(4, -1)
    strike = (contact > 0) & (confirm > 0)
    payload = value*contact.sigmoid()*confirm.sigmoid()
    if reset is not None:
        # A silent BOS writes zero. A firing BOS writes normally, but reads nothing.
        payload = torch.where(strike, payload, 0.)
        strike = strike | reset[:, None]
    # Row zero is inherited state. The last strike strictly before t owns its read.
    rows = torch.arange(1, len(drive)+1, device=drive.device)[:, None]
    owner = torch.where(strike, rows, 0).cummax(0).values
    history = torch.cat((initial[None], payload)).gather(0, owner)
    prior = torch.cat((initial[None], history[:-1]))
    if reset is not None:
        prior = prior.masked_fill(reset[:, None], 0.)
    return fn.silu(read)*prior, history[-1].detach().clone()


@dataclass(frozen=True)
class FieldConfig:
    width: int = 512
    layers: int = 9
    hidden: int = 2048
    rank: int = 8
    taps: int = 0
    relay: bool = False
    phase: bool = False
    bridge: str = ""
    tapScale: float = 1.
    register: bool = False
    normalizeKeys: bool = False
    fade: bool = False
    neuralWeight: float = 0.
    rows: int = 4
    cols: int = 8
    k: int = 8
    mode: str = "diffuse"
    activation: str = "topk"
    threshold: float = .25
    loss: str = "adaptive"
    recentWeight: float = 0.
    recentWindow: int = 12
    weights: tuple = (.12, .04, .02, .02)
    beta: float = .2
    vocab: int = 16384
    stride: int = 16
    slots: int = 2**22
    ring: int = 2**21
    literal: bool = True
    imprint: str = ""
    readout: bool = True
    readoutStd: float = .35
    fastScan: bool = True
    fastMemory: bool = True
    fastField: bool = True

    def __post_init__(self):
        n = self.rows*self.cols
        if self.register and not self.phase:
            raise ValueError("register requires a separate current content projection")
        if not math.isfinite(self.tapScale) or (not self.phase and self.tapScale != 1.):
            raise ValueError("tap scale is for staggered initialization only")
        if self.bridge not in ("", "delay", "drive") or (self.bridge and not self.phase):
            raise ValueError("bridge requires staggered content")
        if (not math.isfinite(self.neuralWeight) or self.neuralWeight < 0
                or (self.neuralWeight and (self.loss != "ce" or self.recentWeight))):
            raise ValueError("neural supervision requires plain CE")
        if self.taps < 0 or ((self.relay or self.phase) and not self.taps) or (self.relay and self.phase):
            raise ValueError("choose at most one of relay and phase, with positive delay count")
        if (not math.isfinite(self.recentWeight) or self.recentWeight < 0 or self.recentWindow < 1
                or (self.recentWeight and self.loss != "ce")):
            raise ValueError("recent supervision requires CE and a positive window")
        if self.mode == "bank" and self.hidden % (9 if self.width == 32 else 64):
            raise ValueError("partial bank head")
        if self.mode not in compactModes and (
                min(self.rows, self.cols) < 2 or self.hidden % n or not 1 <= self.k <= n):
            raise ValueError("invalid plane shape or active count")
        if self.mode in compactModes and (self.loss != "ce" or self.taps or self.literal):
            raise ValueError("compact planes require CE without taps or tape")
        if self.mode in eventModes:
            if not self.taps or self.phase or self.relay or self.hidden % 4:
                raise ValueError("event planes require input delays and four complete blocks")
            if self.loss != "ce" and not (self.mode != "rootLock" and self.loss == "fixed" and self.k == 1):
                raise ValueError("only one-of-four routers support fixed predictive supervision")
        if self.mode in ("logicStack", "memColumns"):
            if self.layers < 2 or self.width % 4 or self.phase or self.register:
                raise ValueError("mid-stack modules require four full planes and a dense field backbone")
            if self.mode == "logicStack" and (self.width % (4*n) or self.width < 8*n):
                raise ValueError("need at least two symbol choices per site")
        if self.mode not in ("logicStack", "memColumns", "diffuse", "transport", "dual",
                             "event", "isolated", *compactModes, *eventModes):
            raise ValueError(self.mode)
        if self.activation not in ("topk", "threshold") or self.loss not in ("ce", "fixed", "adaptive"):
            raise ValueError("unknown activation or objective")
        if len(self.weights) != 4 or any(not math.isfinite(w) or w < 0 for w in (*self.weights, self.beta)):
            raise ValueError("expected four nonnegative loss shares and a gradient budget")


def fieldConfig(size, **overrides):
    if size == "tiny":
        cfg = FieldConfig(width=32, layers=2, hidden=16, rank=13, rows=2, cols=2, k=2,
                          vocab=320, stride=4, slots=128, ring=128)
    elif size == "proxy":
        cfg = FieldConfig()
    else:
        raise ValueError(size)
    return replace(cfg, **overrides)


def selectSites(scores, strength, cfg):
    sites = scores.argsort(dim=-1, descending=True, stable=True)[:, :cfg.k].contiguous()
    selected = scores.gather(1, sites)
    pulse = selected.sigmoid()
    if cfg.activation == "threshold":
        pulse = pulse*(selected > cfg.threshold)
    return sites, pulse, pulse*strength.gather(1, sites).sigmoid()


class FieldPlane(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, h = cfg.width, cfg.hidden
        n = cfg.rows*cfg.cols
        if cfg.phase:
            # Start lanes at staggered short lags; all taps learn independently.
            weights = torch.zeros(cfg.taps, h)
            lanes = torch.arange(h)
            weights[lanes % min(4, cfg.taps), lanes] = cfg.tapScale
            self.taps = nn.Parameter(weights)
        elif cfg.taps:
            self.taps = nn.Parameter(torch.randn(cfg.taps, d)*(.5/cfg.taps**.5))
        else:
            self.lag = nn.Sequential(nn.Linear(d, cfg.rank, bias=False), nn.Linear(cfg.rank, d, bias=False))
        self.drive = nn.Linear(d, 3*h, bias=False)
        self.out = nn.Linear(h, d, bias=False)
        self.charge = nn.Parameter(torch.randn(n, h//n)/(h//n)**.5)
        self.strength = nn.Parameter(torch.randn(n, h//n)/(h//n)**.5)
        self.bias = nn.Parameter(torch.zeros(2, n))

    def forward(self, x, previous, memory, reset, pos=None):
        cfg = self.cfg
        u = rms(x)
        if cfg.taps:
            if reset is not None and pos is None:
                times = torch.arange(len(x), device=x.device)
                pos = times - (times*reset).cummax(0).values
            source = u
            if cfg.phase:
                drive = self.drive(u).float()
                source = drive[:, :cfg.hidden]
            context = torch.cat((previous, source))
            delay = delayMix(context, self.taps, pos, cfg.fastField)
            carry = context[-cfg.taps:]
        else:
            lag = torch.cat((previous[None], u[:-1]))
            if reset is not None:
                lag = lag.masked_fill(reset[:, None], 0.)
            delay = self.lag(lag)
            carry = u[-1]
        if not cfg.phase:
            drive = self.drive(u + delay)
        z, gate, decay = drive.view(len(x), 3, cfg.rows*cfg.cols, -1).float().unbind(1)
        if cfg.phase:
            z = z + delay.view_as(z)
        scores = (self.charge*z).sum(-1)+self.bias[0]
        strength = (self.strength*gate).sum(-1)+self.bias[1]
        sites, pulse, gain = selectSites(scores, strength, cfg)
        field = transmit(z, sites, pulse, gain, cfg.rows, cfg.cols, cfg.mode, cfg.fastField).flatten(1)
        # A private register can retain current content regardless of site membership.
        # Only the sparse field moves between sites.
        write = source if cfg.register else field
        keep, add = coefficients(write, decay.flatten(1), reset, cfg.mode, cfg.fastField, cfg.register)
        history = scan(keep, add, memory, cfg.fastScan)
        traces = torch.cat((memory[None], history[:-1]))
        prior = traces.mean(1) if cfg.mode == "dual" else traces[:, 0]
        gate = gate.flatten(1)
        # Optionally keep a linear delay path even at silent sites.
        bypass = None
        if cfg.bridge:
            bypass = delay if cfg.bridge == "delay" else z.flatten(1)
        response = bridgeRead(field, prior, gate, bypass, reset, cfg.fastField)
        update = self.out(response)
        if cfg.relay:
            update = update + delay/cfg.width**.5
        output = x + update/cfg.layers**.5
        with torch.no_grad():
            active = torch.zeros_like(scores).scatter_(1, sites, (pulse > 0).float())
            diagnostics = (active.mean(0), pulse.mean(), gain.mean())
        return output, carry.detach(), history[-1].detach(), scores, diagnostics


class CompactPlane(nn.Module):
    """Spend the field projection budget on either recurrent or addressed lanes."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.drive = nn.Linear(cfg.width, 3*cfg.hidden, bias=False)
        self.out = nn.Linear(cfg.hidden, cfg.width, bias=False)
        if cfg.mode == "bank":
            self.span, self.head = (8, 9) if cfg.width == 32 else (32, 64)
            prior = torch.zeros(cfg.hidden//self.head, self.span)
            if cfg.fade:
                slopes = torch.linspace(0., 1., len(prior))
                prior = slopes[:, None]*torch.arange(1-self.span, 1)
            self.bias = nn.Parameter(prior)
            self.scale = nn.Parameter(torch.ones(cfg.hidden))

    def forward(self, x, memory, pos):
        cfg = self.cfg
        drive = self.drive(rms(x))
        if cfg.mode in duetModes:
            response, carry = duetRead(drive, memory, pos, cfg.mode, cfg.fastField)
        elif cfg.mode == "latch":
            value, gate, clock = drive.float().chunk(3, -1)
            reset = None if pos is None else pos == 0
            keep, add = coefficients(value, clock, reset, cfg.mode, cfg.fastField, True)
            history = scan(keep, add, memory, cfg.fastScan)
            response = history[:, 0]*fn.silu(gate)
            carry = history[-1]
        else:
            query, pairs = drive.split([cfg.hidden, 2*cfg.hidden], -1)
            cache, depth = memory
            if pos is None:
                pos = depth+torch.arange(len(x), device=x.device)
            if cfg.normalizeKeys:
                qk, value = drive.split([2*cfg.hidden, cfg.hidden], -1)
                units = rms(qk.reshape(len(x), -1, self.head).float()).reshape_as(qk)
                query, pairs = torch.cat((units.to(value.dtype), value), -1).split(
                    [cfg.hidden, 2*cfg.hidden], -1)
            context = torch.cat((cache.to(pairs.dtype), pairs))
            response = bankRead(query, context, self.bias, pos, cfg.fastField)
            response = response*self.scale
            carry = (context[-self.span:].detach().clone(), min(self.span, depth+len(x)))
        return x+self.out(response)/cfg.layers**.5, carry


class EventPlane(nn.Module):
    """Input delays precede routing; selected projections share a recurrent bus."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.sparse = cfg.mode != "rootLock"
        h = cfg.hidden//4 if self.sparse else cfg.hidden
        taps = torch.zeros(cfg.taps, d)
        channels = torch.arange(d)
        taps[channels % min(4, cfg.taps), channels] = 1.
        self.taps = nn.Parameter(taps)
        if self.sparse:
            self.router = nn.Linear(d, 4, bias=False)
            self.drive = nn.Parameter(torch.empty(4, 3*h, d).uniform_(-d**-.5, d**-.5))
            self.out = nn.Parameter(torch.empty(4, d, h).uniform_(-h**-.5, h**-.5))
        else:
            self.drive = nn.Linear(d, 3*h)
            nn.init.zeros_(self.drive.bias)
            self.out = nn.Linear(h, d, bias=False)

    def forward(self, x, previous, memory, reset, pos):
        cfg = self.cfg
        context = torch.cat((previous, rms(x)))
        u = context[cfg.taps:] + delayMix(context, self.taps, pos, cfg.fastField)
        counts = scores = None
        if self.sparse:
            scores = self.router(u).float()
            peak, routes = scores.max(1)
            firing = routes[:, None] == torch.arange(4, device=x.device)
            counts = firing.sum(0)
            layout = None
            if u.is_cuda and len(u) and pulseTile(cfg.width, cfg.hidden//4, cfg.fastField) == 32:
                layout = pulseOrder(routes)
            drive = pulseLinear(u, self.drive, routes, cfg.fastField, layout)
        else:
            drive = self.drive(u)
        value, gate, trigger = drive.float().chunk(3, -1)
        if cfg.mode == "rootLock":
            response, carry = rootRead(value, gate, trigger, memory, reset, cfg.fastField)
        else:
            keep, add = coefficients(value, trigger, reset, cfg.mode, cfg.fastField, True)
            if cfg.mode == "pulseResonance":
                # Each bus ticks only on its own events. A boundary clears even silent buses.
                active = firing[:, :, None]
                hold = True if reset is None else ~reset[:, None, None]
                keep = torch.where(active, keep, hold)
                history = scan(keep, add*active, memory, cfg.fastScan)
                past = torch.cat((memory[None], history[:-1]))
                own = (past*active).sum(1)
                prior = .5*(own+past.mean(1))
            else:
                history = scan(keep, add, memory, cfg.fastScan)
                prior = torch.cat((memory, history[:-1, 0]))
            response = bridgeRead(value.contiguous(), prior, gate, None, reset, cfg.fastField)
            carry = history[-1].detach()
        if self.sparse:
            update = pulseLinear(response*peak.sigmoid()[:, None], self.out, routes, cfg.fastField, layout)
        else:
            update = self.out(response)
        return x+update/cfg.layers**.5, context[-cfg.taps:].detach(), carry, counts, scores


class SlateV4(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.lexicon = nn.Parameter(torch.randn(cfg.vocab, cfg.width)/cfg.width**.5)
        self.compact = cfg.mode in compactModes
        self.event = cfg.mode in eventModes
        plane = EventPlane if self.event else CompactPlane if self.compact else FieldPlane
        self.planes = nn.ModuleList(plane(cfg) for _ in range(cfg.layers))
        if cfg.mode == "pulseClasp":
            lanes = claspWidth(cfg)
            self.contacts = nn.Linear(cfg.width, 4*lanes, bias=False)
            self.release = nn.Linear(lanes, cfg.width, bias=False)
        self.readout = makeReadout(cfg)
        if cfg.literal:
            self.literal = Literal(cfg)
            self.copy = copyGate(cfg.width)
        self.imprint = Imprint(cfg.width, cfg.imprint) if cfg.imprint else None
        if cfg.mode == "logicStack":
            self.logic = LogicStack(cfg)
        if cfg.mode == "memColumns":
            self.columns = MemoryColumns(cfg)
        self.scoreTargets = scoreTargets

    def newState(self, packed=False):
        cfg = self.config
        zeros = self.lexicon.new_zeros
        channels = cfg.hidden if cfg.phase else cfg.width
        lagShape = (cfg.layers, cfg.taps, channels) if cfg.taps else (cfg.layers, cfg.width)
        state = dict(lag=zeros(*lagShape),
                     traces=zeros(cfg.layers, 2 if cfg.mode in ("dual", *duetModes) else 1, cfg.hidden))
        if self.event:
            if cfg.mode == "pulseClasp":
                state["clasp"] = zeros(claspWidth(cfg))
            buses = {"rootLock": 2, "pulseResonance": 4}.get(cfg.mode, 1)
            state["traces"] = zeros(cfg.layers, buses,
                                    cfg.hidden if cfg.mode == "rootLock" else cfg.hidden//4)
        if cfg.mode == "bank":
            state = dict(banks=[(zeros(p.span, 2*cfg.hidden), 0) for p in self.planes])
        if self.imprint and not packed:
            size = self.imprint.span-1
            state.update(recentIds=self.lexicon.new_full((size,), -1, dtype=torch.long), writes=zeros(size))
        if cfg.literal and not packed:
            device = self.lexicon.device
            state.update(position=0, anchors=torch.full((15,), -1, dtype=torch.long, device=device),
                         banks=torch.full((3*cfg.slots,), -1, dtype=torch.long, device=device),
                         ring=torch.zeros(cfg.ring, dtype=torch.int16, device=device))
        return state

    def forward(self, ids, state=None, targets=None, lastOnly=False, layout=None, targetOnly=False,
                deferLoss=False):
        if layout is not None and state is not None:
            raise ValueError("packed documents cannot inherit state")
        if (lastOnly and targets is not None) or (targetOnly and targets is None):
            raise ValueError("incompatible scoring arguments")
        cfg = self.config
        state = self.newState(layout is not None) if state is None else state
        reset = None if layout is None else layout.pos == 0
        x = lexical = self.lexicon[ids]
        if cfg.mode == "pulseClasp":
            # Bypass both lag and routing; inject once, after the first pulse.
            release, state["clasp"] = claspRead(self.contacts(rms(x)), state["clasp"], reset)
        lags, traces, occupancy, pulses, gains = [], [], [], [], []
        for i, plane in enumerate(self.planes):
            if self.event:
                x, lag, carry, counts, scores = plane(x, state["lag"][i], state["traces"][i], reset,
                                                      None if layout is None else layout.pos)
                if i == 0 and cfg.mode == "pulseClasp":
                    x = x + self.release(release)
                lags.append(lag)
                traces.append(carry)
                if counts is not None:
                    occupancy.append(counts)
                continue
            if self.compact:
                memory = state["banks"][i] if cfg.mode == "bank" else state["traces"][i]
                x, carry = plane(x, memory, None if layout is None else layout.pos)
                traces.append(carry)
                continue
            x, lag, carry, scores, diagnostics = plane(
                x, state["lag"][i], state["traces"][i], reset, None if layout is None else layout.pos)
            lags.append(lag)
            traces.append(carry)
            if i == cfg.layers//2 - 1 and cfg.mode == "logicStack":
                x = self.logic(x)
            if i == cfg.layers//2 - 1 and cfg.mode == "memColumns":
                x, state["columns"] = self.columns(x, lexical, layout, state.get("columns"))
            usage, pulse, gain = diagnostics
            occupancy.append(usage)
            pulses.append(pulse)
            gains.append(gain)
        stats = {}
        if self.event:
            state.update(lag=torch.stack(lags), traces=torch.stack(traces))
            if occupancy:
                counts = torch.stack(occupancy)
                stats["routing"] = counts.float()/len(x)
                tile = pulseTile(cfg.width, cfg.hidden//4, x.is_cuda and cfg.fastField)
                stats["projectionRows"] = (((counts+tile-1)//tile)*tile).sum().float()
        elif cfg.mode == "bank":
            state.update(banks=traces)
        elif self.compact:
            state.update(traces=torch.stack(traces).detach())
        else:
            state.update(lag=torch.stack(lags), traces=torch.stack(traces))
            stats = dict(routing=torch.stack(occupancy), pulse=torch.stack(pulses),
                         strength=torch.stack(gains), stateNorm=state["traces"].norm())
        features = rms(x[-1:] if lastOnly and not self.imprint else x)
        y = features[-1:] if lastOnly else features
        logits = fn.linear(self.readout(y), self.lexicon)
        gate = candidates = None
        if cfg.literal:
            candidates = self.literal(ids, state, layout)
            if lastOnly:
                candidates = candidates[-1:]
            gate = self.copy(y).float()
            stats.update(candidate=candidates, literalHits=(candidates >= 0).float().mean())
        if targetOnly:
            logP = self.scoreTargets(logits, targets, gate, candidates, needWinner=False)[0]
        else:
            logP = scoreDistribution(logits, gate, candidates)
        if self.imprint:
            previous = (state["recentIds"], state["writes"]) if layout is None else None
            logP, carry, stats["imprintRate"] = self.imprint(
                logP, ids, features, previous, None if layout is None else layout.pos,
                targets if targetOnly else None)
            if carry is not None:
                state["recentIds"], state["writes"] = carry
        aux = x.new_zeros(())
        supervised = not self.compact and (not self.event or cfg.loss == "fixed")
        if supervised and targets is not None and torch.is_grad_enabled() and scores.requires_grad:
            if deferLoss and cfg.loss != "ce" and sum(cfg.weights):
                aux = FieldObjective(scores, targets, reset, cfg)
            else:
                lm = -logP.mean() if targetOnly else fn.nll_loss(logP, targets)
                aux, logs = fieldLoss(scores, targets, reset, lm, cfg)
                stats.update(logs)
                if cfg.neuralWeight:
                    neural = fn.cross_entropy(logits.float(), targets)
                    aux = cfg.neuralWeight*neural
                    stats.update(neural=neural.detach())
                if cfg.recentWeight:
                    recent, rate = recentLoss(logits, ids, targets, None if layout is None else layout.pos,
                                              cfg.recentWindow)
                    aux = cfg.recentWeight*recent
                    stats.update(recent=recent.detach(), recentRate=rate)
        return logP, state if layout is None else None, aux, stats
