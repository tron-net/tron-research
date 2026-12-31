"""CPU-only LR selection and paired replication on generated packs."""

import argparse
import json
import math
import statistics
import tempfile
from pathlib import Path

import torch

from .experiments import grid, modelName, packCost, schedule
from .screen import computePlan, measureHeld, prepare
from .train import train


def study(fixture, arms, rates, seeds, updates=None):
    """Seed 17 sees dev only. Other seeds see test at one frozen LR per arm."""
    if 17 in seeds or len(set(seeds)) != len(seeds):
        raise ValueError("use distinct replication seeds other than 17")
    if not rates or any(not math.isfinite(lr) or lr <= 0 for lr in rates):
        raise ValueError("expected positive learning rates")
    if updates is not None and updates < 1:
        raise ValueError("expected positive update count")
    torch.set_num_threads(1)
    configs = grid("tiny")
    budget, count = computePlan(configs, 128, 64)
    with tempfile.TemporaryDirectory() as tmp:
        codec, splits = prepare(Path(tmp), True, 128, updates or count, 32, fixture)
    records = splits["train"]
    rows = []
    for arm in arms:
        cfg = configs[arm]
        if updates is None:
            steps, cost = schedule(arm, cfg, records, budget)
            if cost < .98*budget:
                raise RuntimeError("unmatched compute")
        else:
            steps = updates
            cost = sum(packCost(arm, cfg, len(ids)) for ids, _, _ in records)

        answerScores = {}

        def trial(seed, rate):
            signature = dict(arm=arm, peakLr=rate, seed=seed, packed=True)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                codec.save(path/"tokenizer.json")
                model, metrics = train(modelName(arm), path, codec, iter(records), "tiny", steps,
                                       1, steps, "cpu", signature, cfg, quiet=True)
            if metrics["totalFlops"] != cost:
                raise RuntimeError("training and plan disagree")
            split = "dev" if seed == 17 else "test"
            isRemap = fixture in ("remap", "longRemap")
            result = measureHeld(model, splits[split], cfg.stride, "cpu", remap=isRemap)
            if isRemap and seed != 17:
                answerScores[seed] = result["answerBpb"]
                rowCounts["answers"] = result["answers"]
            return result["bpb"], metrics, sum(p.numel() for p in model.parameters())

        dev, rowCounts = {}, {}
        for rate in rates:
            dev[rate], metrics, params = trial(17, rate)
        best = min(dev, key=dev.get)
        test, speeds = {}, []
        for seed in seeds:
            test[seed], metrics, _ = trial(seed, best)
            speeds.append(metrics["trainTps"])
        row = dict(arm=arm, fixture=fixture, dev=dev, lr=best, boundary=best in (min(rates), max(rates)),
                   params=params, updates=steps, flops=cost, tokens=metrics["totalTokens"],
                   trainBytes=metrics["totalBytes"], testBytes=sum(r[2] for r in splits["test"]),
                   test=test)
        if test:
            row.update(mean=statistics.mean(test.values()), medianTps=statistics.median(speeds))
        if answerScores:
            row.update(answerBpb=statistics.mean(answerScores.values()), answerScores=answerScores, **rowCounts)
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if max(r["params"] for r in rows) > 1.02*min(r["params"] for r in rows):
        raise RuntimeError("unmatched parameters")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=["grammar", "echo", "shift", "remap", "longRemap"], default="grammar")
    parser.add_argument("--arms", nargs="+", choices=sorted(grid("tiny")), required=True)
    parser.add_argument("--rates", nargs="+", type=float, default=[.003, .006, .012, .024, .048])
    parser.add_argument("--seeds", nargs="+", type=int, default=[], help="omit for dev only")
    parser.add_argument("--updates", type=int, help="equal updates instead of equal estimated FLOPs")
    args = parser.parse_args()
    study(args.fixture, args.arms, args.rates, args.seeds, args.updates)


if __name__ == "__main__":
    main()
