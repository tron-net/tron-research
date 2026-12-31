"""Matched synthetic optimizer steps, without data loading, probes or checkpoints."""

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.nn import functional as fn

from .data import unpack
from .kernels import available
from .model import sizes
from .train import buildModel, makeOptimizer


def fixture(cfg, tokens, device):
    generator = torch.Generator().manual_seed(71)
    labels = torch.randint(0, 256, (tokens,), generator=generator)
    lengths = [len(part) for part in labels.chunk(4)]
    return unpack((labels.tolist(), lengths, tokens), cfg.stride, device), lengths


def measure(case, cfg, tokens, steps, warmup, device, compileModel):
    gpu = device == "cuda"
    reference = case == "reference"
    name = case if case in ("transformer", "mamba") else "slate"
    if reference:
        cfg = replace(cfg, fastScan=False, fastSettle=False, fastMemory=False)
    elif case == "oneSweep":
        cfg = replace(cfg, sweeps=1)
    elif case == "noStores":
        cfg = replace(cfg, literal=False, semantic=False)
    torch.manual_seed(17)
    (ids, labels, layout), lengths = fixture(cfg, tokens, device)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    compiled = compileModel and available(ids) and not reference
    model = buildModel(name, cfg, device, compiled)
    optimizer = makeOptimizer(model, gpu)
    if reference:
        chunks = [(x, y, None) for x, y in zip(ids.split(lengths), labels.split(lengths))]
    else:
        chunks = [(ids, labels, layout)]

    def stamp():
        if gpu:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return time.perf_counter()

    def update():
        times = []
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for x, y, positions in chunks:
            start = stamp()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
                scores, _, aux, _ = model(x, targets=y, layout=positions, targetOnly=not reference)
                loss = fn.nll_loss(scores, y) if reference else -scores.mean()
                objective = (loss+aux)*(len(y)/tokens)
            middle = stamp()
            objective.backward()
            end = stamp()
            times.extend([("forward", start, middle), ("backward", middle, end)])
            total = total + loss.detach()*(len(y)/tokens)
        start = stamp()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        times.append(("optimizer", start, stamp()))
        return times, total, norm

    for _ in range(warmup):
        update()
    if gpu:
        torch.cuda.synchronize()
    start = time.perf_counter()
    results = [update() for _ in range(steps)]
    if gpu:
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    stageMs = dict(forward=0., backward=0., optimizer=0.)
    for times, loss, norm in results:
        if not torch.isfinite(loss+norm):
            raise FloatingPointError(case)
        for stage, left, right in times:
            stageMs[stage] += (left.elapsed_time(right) if gpu else 1000*(right-left))/steps
    return dict(case=case, device=torch.cuda.get_device_name() if gpu else "cpu",
                torchVersion=str(torch.__version__), bf16=gpu, triton=available(ids),
                compiled=compiled, config=asdict(cfg), steps=steps, warmup=warmup,
                params=sum(p.numel() for p in model.parameters()), tokens=tokens,
                documents=lengths, packed=not reference, targetOnly=not reference,
                seconds=elapsed, tokensPerSecond=tokens*steps/elapsed, stageMs=stageMs,
                firstMeasuredLM=results[0][1].item(), lastLM=results[-1][1].item(),
                peakDeviceMiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None)


def benchmark(cfg, tokens, steps, device, compileModel, path=None, warmup=2,
              cases=("reference", "slate", "oneSweep", "noStores", "transformer", "mamba")):
    for case in cases:
        result = measure(case, cfg, tokens, steps, warmup, device, compileModel)
        line = json.dumps(result, allow_nan=False)
        print(line, flush=True)
        if path:
            with path.open("a") as handle:
                print(line, file=handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--size", choices=["tiny", "proxy"], default="tiny")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cases", nargs="+", choices=["reference", "slate", "oneSweep",
                                                       "noStores", "transformer", "mamba"])
    args = parser.parse_args()
    if min(args.tokens, args.steps, args.warmup) < 1:
        parser.error("positive tokens, steps and warmup required")
    if args.device == "cpu":
        torch.set_num_threads(1)
    elif not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("BF16 CUDA device required")
    options = dict(cases=args.cases) if args.cases else {}
    benchmark(sizes[args.size], args.tokens, args.steps, args.device, args.compile,
              args.out, args.warmup, **options)


if __name__ == "__main__":
    main()
