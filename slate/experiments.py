"""Named, reproducible interventions and the packed-training arithmetic ledger."""

from dataclasses import replace

from .columns import columnCost
from .controls import attentionShape, queryBlock
from .ledger import ledger
from .logic import logicCost
from .model import sizes
from .planar import claspWidth, duetModes, eventModes, fieldConfig
from .pulse import paddedRows, pulseTile


controlNames = ("transformer", "transformerLiteral", "full", "local", "band", "mamba",
                "localImprint", "bandImprint", "mambaImprint")


def grid(size):
    cfg = fieldConfig(size)
    tiny = size == "tiny"
    delay = dict(taps=10, hidden=20 if tiny else cfg.hidden, loss="ce")
    phase = dict(delay, taps=16 if tiny else 4, phase=True)
    bridge = dict(phase, bridge="delay", imprint="imprint")
    broad = dict(bridge, layers=1 if tiny else 6, hidden=40 if tiny else 3072)
    register = dict(broad, register=True, bridge="")
    bank = dict(layers=1 if tiny else 6, hidden=45 if tiny else 3072,
                loss="ce", imprint="imprint", literal=False, mode="bank")
    duet = dict(bank, mode="duet", hidden=46 if tiny else 3072, imprint="")
    variants = {
        **{mode: dict(broad, phase=False, bridge="", mode=mode) for mode in eventModes},
        "pulseClasp": dict(broad, phase=False, bridge="", mode="pulseClasp", hidden=20 if tiny else 3072),
        "pulseFixed": dict(broad, phase=False, bridge="", mode="pulseBlocks", loss="fixed", k=1),
        "pulseResonantFixed": dict(broad, phase=False, bridge="", mode="pulseResonance", loss="fixed", k=1),
        "default": {}, "ce": dict(loss="ce"), "fixed": dict(loss="fixed"),
        "memColumns": dict(mode="memColumns", loss="fixed"),
        "logicStack": dict(mode="logicStack", loss="fixed"),
        "fixedNoTape": dict(loss="fixed", literal=False),
        "ceNoTape": dict(loss="ce", literal=False),
        "delay": delay, "relay": dict(delay, relay=True),
        "relaySelf": dict(delay, relay=True, mode="isolated"),
        "relayNoCopy": dict(delay, relay=True, literal=False),
        "recent": dict(loss="ce", recentWeight=.3),
        "delayRecent": dict(delay, recentWeight=.3),
        "relayRecent": dict(delay, relay=True, recentWeight=.3),
        "uniform": dict(loss="ce", imprint="uniform"),
        "rhythm": dict(loss="ce", imprint="rhythm"),
        "imprint": dict(loss="ce", imprint="imprint"),
        "imprintSelf": dict(loss="ce", imprint="imprint", mode="isolated"),
        "imprintNoTape": dict(loss="ce", imprint="imprint", literal=False),
        "imprintDelay": dict(delay, imprint="imprint"),
        "phase": phase, "phaseImprint": dict(phase, imprint="imprint"),
        "phaseSelf": dict(phase, mode="isolated"),
        "bridge": bridge, "bridgeDrive": dict(bridge, bridge="drive"),
        "bridgeNeural": dict(bridge, neuralWeight=.25),
        "broad": broad, "broadPhase": dict(broad, bridge=""),
        "broadDrive": dict(broad, bridge="drive"),
        "broadNoTape": dict(broad, literal=False),
        "broadPlain": dict(broad, literal=False, imprint=""),
        "broadSelf": dict(broad, mode="isolated"),
        "broadZero": dict(broad, tapScale=0.),
        "broadSoft": dict(broad, tapScale=.25),
        "broadCold": dict(broad, readoutStd=.1),
        "register": register,
        "registerFixed": dict(register, loss="fixed"),
        "registerAdaptive": dict(register, loss="adaptive"),
        "bank": bank,
        "bankNorm": dict(bank, normalizeKeys=True),
        "bankBare": dict(bank, normalizeKeys=True, imprint=""),
        "bankFade": dict(bank, normalizeKeys=True, fade=True),
        "bankFast": dict(bank, normalizeKeys=True, fade=True, imprint=""),
        "bankCold": dict(bank, readoutStd=.1),
        "bankChill": dict(bank, normalizeKeys=True, readoutStd=.1),
        "bankPlain": dict(bank, imprint=""),
        "latch": dict(bank, mode="latch", hidden=46 if tiny else 3072),
        "duet": duet,
        "duetLinear": dict(duet, mode="duetLinear"),
        "duetCopy": dict(duet, imprint="imprint"),
        "duetPrior": dict(duet, mode="duetPrior"),
        "duetStack": dict(duet, mode="duetPrior", layers=2*duet["layers"], hidden=duet["hidden"]//2),
        "duetPriorCopy": dict(duet, mode="duetPrior", imprint="imprint"),
        "registerSelf": dict(register, mode="isolated"),
        "registerPlain": dict(register, literal=False, imprint=""),
        "registerNoTape": dict(register, literal=False),
        "registerBridge": dict(broad, register=True),
        "registerSoft": dict(broad, register=True, tapScale=.25),
        "predict": dict(weights=(.12, .04, 0., 0.)),
        "threshold": dict(activation="threshold"),
        "strict": dict(activation="threshold", threshold=.8),
        "transport": dict(mode="transport"), "dual": dict(mode="dual"),
        "event": dict(mode="event"), "eventCe": dict(mode="event", loss="ce"),
        "isolated": dict(mode="isolated"), "noCopy": dict(literal=False),
        "sparse": dict(k=cfg.k//2), "wide": dict(k=cfg.k*2),
        "dense": dict(k=cfg.rows*cfg.cols),
        "square": dict(rows=4, cols=4, k=8 if tiny else 4),
        "largeGrid": (dict(rows=2, cols=4, k=4) if tiny else dict(rows=8, cols=8, k=16)),
        "dualThreshold": dict(activation="threshold", mode="dual"),
        "signedSparse": dict(mode="transport", k=cfg.k//2),
    }
    for index, key in enumerate(("Next", "Ahead", "Balance", "Budget")):
        variants["no"+key] = dict(weights=tuple(0. if i == index else w
                                                for i, w in enumerate(cfg.weights)))
        variants["fixedNo"+key] = dict(variants["no"+key], loss="fixed")
    arms = {name: replace(cfg, **changes) for name, changes in variants.items()}
    arms.update({name: sizes[size] for name in (*controlNames, "v3")})
    return arms


def modelName(arm):
    if arm in controlNames:
        return arm
    return "slate" if arm == "v3" else "v4"


def projectionCost(cfg, rows):
    """Rows summed over layers. Four matrices, two FLOPs/MAC, forward + dX + dW."""
    active = cfg.hidden if cfg.mode == "rootLock" else cfg.hidden//4
    return 24*cfg.width*active*rows


def packCost(arm, cfg, tokens, projectionRows=None):
    """Estimated training FLOPs, not hardware counters. See README_SMOKE.md."""
    d, v = cfg.width, cfg.vocab
    head = 2*d*(v+d)+5*v
    if arm == "transformerLiteral":
        head += 2*d+12
        arm = "transformer"
    impulse = "imprint" if arm.endswith("Imprint") else getattr(cfg, "imprint", "")
    if impulse:
        # Scalar projections, 16 padded impulse weights and target-only log mixture.
        head += 2*min(16, d)*(2 if impulse == "imprint" else 1)+16*10+24
        arm = arm.removesuffix("Imprint")
    tiny = d == 32
    extra = 0
    if arm in ("transformer", "full", "local", "band"):
        layers, inner = (1, 20) if tiny else (getattr(cfg, "attentionLayers", 12), 1344)
        headWidth, window = attentionShape(arm, d)
        pairs = tokens*tokens
        if arm == "band":
            block = queryBlock(d)
            pairs = (tokens+(-tokens % block))*(window+block-1)
        core = layers*(2*(4*d*d+3*d*inner)+20*d+6*inner)
        extra = 3*layers*(4*d+5*(d//headWidth))*pairs
        return 3*tokens*(core+head)+extra
    elif arm == "mamba":
        layers, inner = (1, 40) if tiny else (17, 1056)
        core = layers*(2*inner*(4*d+8+4) + 4*inner*14 + 16*inner + 6*d)
    elif arm == "v3":
        width = 8 if tokens >= 2*cfg.routes else 1
        padded = ((tokens+(cfg.routes-1)*(width-1)+width-1)//width)*width
        padding = 36*cfg.sweeps*d*cfg.shore*cfg.layers*(padded-tokens)
        return round(ledger(cfg)["trainMF"]*1e6*tokens)+padding
    else:
        h, n = cfg.hidden, cfg.rows*cfg.cols
        if cfg.mode in eventModes:
            sparse = cfg.mode != "rootLock"
            if projectionRows is None:
                # Planning bound only. Runtime supplies actual rounded route counts.
                rows = tokens
                if sparse and pulseTile(d, h//4, cfg.fastField) == 32:
                    rows = paddedRows(tokens)
                projectionRows = cfg.layers*rows
            head += (2*d+12) if cfg.literal else 0
            routing = (8*d+16+h//4) if sparse else 0
            dynamics = (28*h if not sparse else 25*(h//4))
            if cfg.mode == "pulseResonance":
                # Four masked clocks, scanned writes and own/pooled reductions.
                dynamics += 16*h
            if cfg.loss == "fixed":
                extra = 4*(22+12*sum(w > 0 for w in cfg.weights))
            if cfg.mode == "pulseClasp":
                # One shared 4-way drive and release per token, not per layer or padded row.
                lanes = claspWidth(cfg)
                extra += 30*d*lanes + 3*(6*d+18*lanes)
            other = 2*d*cfg.taps+9*d+routing+dynamics
            return projectionCost(cfg, projectionRows)+tokens*(3*(head+cfg.layers*other)+extra)
        if cfg.mode in duetModes:
            route = (30 if cfg.mode == "duet" else 27)*h
            return 3*tokens*(head+cfg.layers*(8*d*h+route+8*d))
        if cfg.mode in ("bank", "latch"):
            span = 8 if tiny else 32
            route = (4*h+6*(h//(9 if tiny else 64)))*span+h if cfg.mode == "bank" else 18*h
            return 3*tokens*(head+cfg.layers*(8*d*h+route+8*d+int(cfg.normalizeKeys)*8*h))
        lag = 2*d*cfg.taps if cfg.taps else 4*d*cfg.rank
        if cfg.phase:
            lag = 2*h*cfg.taps+h-d
        if cfg.bridge:
            lag += h
        if cfg.register:
            lag += h
        if cfg.relay:
            lag += 2*d
        traces = 2 if cfg.mode == "dual" else 1
        stencil = (6 if cfg.mode == "isolated" else 15)*cfg.k*(h//n)
        dynamics = (18+6*traces)*h+stencil+12*n
        if cfg.mode == "event":
            dynamics += 4*h
        core = cfg.layers*(8*d*h+lag+dynamics+8*d)
        head += (2*d+12) if cfg.literal else 0
        # Raw terms even for CE logging; only local derivatives and reductions
        # with deferred mixing. The ordinary CE adjoint is already in 3x.
        extra = 22*n
        if cfg.mode == "logicStack":
            extra += logicCost(d)
        if cfg.mode == "memColumns":
            extra += columnCost(d)
        if cfg.neuralWeight:
            # Extra log-softmax, CE reverse and gradient accumulation.
            extra += 10*v
        if cfg.recentWeight:
            # Shortlist likelihood, its adjoint, and merging a dense logit gradient.
            extra += 24*cfg.recentWindow + 2*v
        if cfg.loss != "ce" and sum(cfg.weights):
            extra += 12*n*sum(w > 0 for w in cfg.weights)
    return tokens*(3*(core+head)+extra)


def verifyCost(arm, cfg, metrics, planned):
    actual = metrics["totalFlops"]
    if getattr(cfg, "mode", None) in eventModes:
        rows = metrics["totalProjectionRows"]
        tokens = metrics["totalTokens"]
        if (rows < cfg.layers*tokens or actual > planned
                or metrics["totalProjectionFlops"] != projectionCost(cfg, rows)
                or actual != packCost(arm, cfg, tokens, rows)):
            raise RuntimeError("inconsistent projection tile count")
    elif actual != planned:
        raise RuntimeError("training and endpoint disagree")
    return actual


def schedule(arm, cfg, records, budget):
    """Longest prefix of whole optimizer packs within a common arithmetic budget."""
    total = 0
    for index, (ids, _, _) in enumerate(records):
        cost = packCost(arm, cfg, len(ids))
        if total+cost > budget:
            return index, total
        total += cost
    raise ValueError("insufficient training packs to bracket the budget")
