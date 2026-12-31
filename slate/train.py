"""Single-device training. Only publish a coherent optimizer boundary."""

import hashlib
import json
import math
import os
import random
import resource
import signal
import time
from dataclasses import asdict

import torch
from torch.nn import functional as fn

from .controls import Control
from .data import unpack
from .experiments import packCost, projectionCost
from .kernels import available
from .model import Slate, sizes
from .objective import FieldObjective
from .planar import SlateV4, eventModes


def atomicSave(data, path):
    temp = path.with_suffix(".pt.tmp")
    with temp.open("wb") as handle:
        torch.save(data, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def randomState(device):
    return dict(python=random.getstate(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if device == "cuda" else None)


def restoreRandom(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def buildModel(name, cfg, device, compileModel):
    if name == "v4":
        model = SlateV4(cfg)
    else:
        model = Slate(cfg) if name == "slate" else Control(name, cfg)
    model = model.to(device)
    if compileModel and available(model.lexicon):
        # One dynamic graph per head, no mutable tables or Python counters.
        model.scoreTargets = torch.compile(model.scoreTargets, dynamic=True, fullgraph=True)
    return model


def makeOptimizer(model, gpu, weightDecay=.1):
    decay, noDecay = [], []
    for key, weight in model.named_parameters():
        (noDecay if weight.ndim < 2 or key.endswith(("bias", "mix")) else decay).append(weight)
    return torch.optim.AdamW([dict(params=decay, weight_decay=weightDecay),
                              dict(params=noDecay, weight_decay=0.)],
                             lr=3e-4, betas=(.9, .95), fused=gpu)


def hostMetrics(sums):
    # Transfer scalar diagnostics and route histograms in one synchronization.
    flat = torch.cat([value.reshape(-1) for value in sums.values()]).cpu()
    parts = flat.split([value.numel() for value in sums.values()])
    return {key: part.view_as(value).tolist() for (key, value), part in zip(sums.items(), parts)}


def train(name, folder, codec, stream, size, steps, accumulation, saveEvery, device, manifest,
          config=None, compileModel=False, targetOnly=True, deadline=None, quiet=False):
    path = folder/f"{name}.pt"
    log = folder/f"{name}.jsonl"
    gpu = device == "cuda"
    cfg = config or sizes[size]
    packed = manifest.get("packed", False)
    tokenizer = folder/"tokenizer.json"
    signature = dict(manifest, name=name, size=size, steps=steps, accumulation=accumulation,
                     tokenizer=tokenizer.name, digest=hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
                     device=device, version="3.2", config=asdict(cfg), compileModel=compileModel,
                     targetOnly=targetOnly)
    seed = manifest.get("seed", 17)
    random.seed(seed)
    torch.manual_seed(seed)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    if len(codec.pieces) != cfg.vocab:
        raise ValueError("dictionary size differs from model")
    model = buildModel(name, cfg, device, compileModel)
    options = dict(deferLoss=True) if name == "v4" else {}
    optimizer = makeOptimizer(model, gpu, manifest.get("weightDecay", .1))
    for group in optimizer.param_groups:
        group["lr"] = manifest.get("peakLr", group["lr"])
    warmup = max(1, round(.03*steps))

    def schedule(index):
        if index < warmup:
            return (index+1)/warmup
        return .55+.45*math.cos(math.pi*min(1., (index+1-warmup)/max(1, steps-warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    state, replay, metrics = None, None, {}
    step = cursor = 0
    rng = randomState(device)
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("Incompatible checkpoint: use the original arguments or a fresh --out")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        step, cursor, replay = saved["step"], saved["cursor"], saved["replay"]
        state, rng, metrics = saved["state"], saved["rng"], saved["metrics"]
        if gpu and state is not None:
            if isinstance(state, dict):
                state = {k: v.cuda() if torch.is_tensor(v) else v for k, v in state.items()}
            else:
                state = (state[0], [tuple(v.cuda() for v in carry) for carry in state[1]])
        del saved
        if step < steps:
            for _ in range(cursor):
                next(stream)
        restoreRandom(rng)

    lastSave = time.monotonic()

    def save(reason):
        nonlocal lastSave
        atomicSave(dict(signature=signature, reason=reason, model=model.state_dict(),
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        state=state, rng=rng, step=step, cursor=cursor, replay=replay,
                        metrics=metrics), path)
        lastSave = time.monotonic()

    stopping = False

    def onTerm(signum, frame):
        nonlocal stopping
        stopping = signum

    previous = {sig: signal.signal(sig, onTerm) for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT)}
    updating = False
    try:
        if not path.exists():
            save("initial")
        while step < steps:
            start = time.monotonic()
            if deadline is not None and start >= deadline:
                raise TimeoutError("training deadline reached; resume from checkpoint")
            optimizer.zero_grad(set_to_none=True)
            # Slate mutates tables in place. Retain the previous committed state
            # until all microbatches succeed; controls return new immutable carries.
            pending = state
            if isinstance(state, dict):
                pending = {k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()}
            replayNow = (step+1) % 8 == 0 and replay is not None and accumulation > 1
            fresh = accumulation - int(replayNow)
            batch = [next(stream) for _ in range(fresh)]
            if replayNow:
                batch.append(replay)
            tokens = sum(len(ids)-int(not packed) for ids, _, _ in batch)
            byteCount = sum(count for _, _, count in batch)
            sums = {}
            for i, record in enumerate(batch):
                if packed:
                    inputs, targets, layout = unpack(record, cfg.stride, device)
                    reset = True
                else:
                    ids, reset, _ = record
                    sample = torch.tensor(ids, device=device)
                    inputs, targets, layout = sample[:-1], sample[1:], None
                weight = len(targets)/tokens
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
                    out, carry, aux, stats = model(inputs, None if reset or i == fresh else pending,
                                                   targets=targets, layout=layout, targetOnly=targetOnly,
                                                   **options)
                    loss = -out.mean() if targetOnly else fn.nll_loss(out, targets)
                if i < fresh:
                    pending = carry
                if isinstance(aux, FieldObjective):
                    aux = aux.backward(loss, weight, stats)
                else:
                    ((loss+aux)*weight).backward()
                for key, value in dict(stats, loss=loss, auxiliary=aux).items():
                    if key != "candidate":
                        scale = 1. if key == "projectionRows" else weight
                        sums[key] = sums.get(key, 0.) + value.detach()*scale
            sums["gradNorm"] = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            values = hostMetrics(sums)
            if not math.isfinite(values["loss"] + values["auxiliary"] + values["gradNorm"]):
                raise FloatingPointError("nonfinite objective or gradient")
            lr = optimizer.param_groups[0]["lr"]
            updating = True
            optimizer.step()
            scheduler.step()
            if gpu:
                torch.cuda.synchronize()
            rng = randomState(device)
            step += 1
            cursor += fresh
            state, replay = pending, batch[0]
            seconds = time.monotonic() - start
            totalTokens = metrics.get("totalTokens", 0) + tokens
            totalBytes = metrics.get("totalBytes", 0) + byteCount
            totalSeconds = metrics.get("totalSeconds", 0.) + seconds
            totalBits = metrics.get("totalBits", 0.) + values["loss"]*tokens/math.log(2)
            if packed and "arm" in manifest:
                arm = manifest["arm"]
                if getattr(cfg, "mode", None) in eventModes:
                    rows = tokens*cfg.layers if cfg.mode == "rootLock" else int(values["projectionRows"])
                    flops = packCost(arm, cfg, tokens, rows)
                    values.update(totalProjectionRows=metrics.get("totalProjectionRows", 0)+rows,
                                  totalProjectionFlops=metrics.get("totalProjectionFlops", 0)
                                  +projectionCost(cfg, rows))
                else:
                    flops = sum(packCost(arm, cfg, len(ids)) for ids, _, _ in batch)
                values.update(flops=flops, flopsPerToken=flops/tokens,
                              totalFlops=metrics.get("totalFlops", 0)+flops)
            metrics = dict(model=name, step=step, cursor=cursor, **values, lr=lr,
                           tokens=tokens, bytes=byteCount, seconds=seconds, tokensPerSecond=tokens/seconds,
                           bytesPerSecond=byteCount/seconds, replay=replayNow,
                           totalTokens=totalTokens, totalBytes=totalBytes, totalSeconds=totalSeconds,
                           totalBits=totalBits, trainBpb=totalBits/totalBytes, trainTps=totalTokens/totalSeconds,
                           bpb=values["loss"]*tokens/(math.log(2)*byteCount),
                           peakDeviceMiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
                           peakHostMiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
            updating = False
            line = json.dumps(metrics, allow_nan=False)
            with log.open("a") as handle:
                print(line, file=handle)
            if not quiet:
                print(line, flush=True)
            if stopping:
                save(signal.Signals(stopping).name)
                raise SystemExit(128+stopping)
            if step % saveEvery == 0 or step == steps or time.monotonic()-lastSave >= 1800:
                save("complete" if step == steps else "periodic")
    except (Exception, KeyboardInterrupt):
        # An in-progress optimizer mutation cannot be serialized safely.
        # In that case the last atomic file is the rollback point.
        if not updating:
            save("crash")
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return model.eval(), metrics
