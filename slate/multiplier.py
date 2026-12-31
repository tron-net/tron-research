"""Independent cosine endpoints; dev search, frozen paired test, observed crossings."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from .data import revision
from .experiments import grid, modelName, packCost, verifyCost
from .model import Config
from .preflight import preflight
from .screen import measureHeld, prepare, publish
from .train import train


@dataclass(frozen=True)
class AttentionConfig(Config):
    attentionLayers: int = 12


def ladder(size, arms, rung):
    configs = grid(size)
    result = {}
    for arm in arms:
        cfg = configs[arm]
        if modelName(arm) != "v4":
            cfg = AttentionConfig(**asdict(cfg), attentionLayers=4*rung)
        elif size != "tiny":
            cfg = replace(cfg, layers=cfg.layers*rung//3)
        result[arm] = cfg
    return result


def endpoints(records, budgets):
    result = {}
    total = 0
    for index, (ids, _, _) in enumerate(records):
        budget = budgets[len(result)]
        if total+len(ids) > budget:
            if not index or index in result.values():
                raise ValueError("budgets must resolve to distinct nonempty prefixes")
            result[budget] = index
            if len(result) == len(budgets):
                return result
            if total+len(ids) > budgets[len(result)]:
                raise ValueError("duplicate endpoint")
        total += len(ids)
    raise ValueError("missing bracket pack")


def crossings(reference, candidate):
    """Use one actual candidate endpoint for both ratios. Never extrapolate."""
    result = []
    for target in reference:
        bpb = target["bpb"]
        eligible = [row for row in candidate if row["bpb"] <= bpb]
        base = [row for row in reference if row["bpb"] <= bpb]
        entry = dict(budget=target["budget"], target=bpb, reached=bool(eligible))
        if eligible:
            hit = min(eligible, key=lambda row: row["totalFlops"])
            flops = min(r["totalFlops"] for r in base)/hit["totalFlops"]
            wall = min(r["totalSeconds"] for r in base)/hit["totalSeconds"]
            entry.update(hit=hit["budget"], flops=flops, wall=wall,
                         threeX=min(flops, wall) >= 3)
        result.append(entry)
    return result


def selectRecipe(trial, rates, decays, expand):
    """Bracket a dev minimum, never silently extend an explicit user grid."""
    gridRates = sorted(set(rates))
    rows = [trial(rate, decay) for rate in gridRates for decay in decays]
    for attempt in range(3):
        best = min(rows, key=lambda row: row["bpb"])
        rate = best["rate"]
        boundary = rate in (gridRates[0], gridRates[-1])
        if not expand or not boundary or attempt == 2:
            return dict(rate=rate, decay=best["decay"], boundary=boundary)
        probe = rate/2 if rate == gridRates[0] else rate*2
        gridRates = sorted([*gridRates, probe])
        rows.extend(trial(probe, decay) for decay in decays)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--discardWeights", action="store_true",
                        help="remove each completed trial checkpoint after publishing its metrics")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rung", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--arms", nargs="+", required=True,
                        choices=[a for a in grid("tiny") if modelName(a) == "v4"])
    parser.add_argument("--controls", nargs="+", default=["transformer", "bandImprint"],
                        choices=["transformer", "transformerLiteral", "full", "band", "bandImprint"])
    parser.add_argument("--preset", choices=("fast", "confirm"),
                        help="fast freezes first-endpoint tuning; confirm retunes each horizon through 20M")
    parser.add_argument("--tokens", type=int, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--rates", type=float, nargs="+", help="explicit grid disables automatic edge probes")
    parser.add_argument("--decays", type=float, nargs="+")
    parser.add_argument("--evalPacks", type=int, default=64)
    parser.add_argument("--seconds", type=int, default=1680)
    args = parser.parse_args(argv)
    fast = args.preset == "fast"
    confirm = args.preset == "confirm"
    args.expandRates = args.rates is None
    args.rates = args.rates or [.0003, .001, .003, .006, .01]
    args.testOffset = 64 if confirm else 0
    if fast:
        args.tokens = args.tokens or [500000, 2000000, 6000000]
    elif confirm:
        args.tokens = args.tokens or [500000, 2000000, 6000000, 20000000]
        args.seeds = args.seeds or [131, 151, 181]
    elif not args.tokens:
        parser.error("--tokens required without a preset")
    args.seeds = args.seeds or ([101] if fast else [101, 131, 151])
    args.decays = args.decays or ([.1] if args.preset else [0., .1])
    if (args.tokens != sorted(set(args.tokens)) or min(args.tokens) <= 0 or len(args.tokens) < 2
            or len(set(args.seeds)) != len(args.seeds) or 17 in args.seeds
            or any(not math.isfinite(r) or r <= 0 for r in args.rates)
            or any(not math.isfinite(w) or w < 0 for w in args.decays)
            or min(args.seconds, args.evalPacks) <= 0 or (args.tiny and args.rung != 3)):
        parser.error("invalid budgets, seeds, scale or optimizer grid")
    deadline = time.monotonic()+args.seconds
    torch.set_num_threads(1)
    size, device, tile = ("tiny", "cpu", 128) if args.tiny else ("proxy", "cuda", 2048)
    arms = list(dict.fromkeys([*args.controls, *args.arms]))
    configs = ladder(size, arms, args.rung)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {k: v for k, v in vars(args).items() if k not in ("seconds", "out") and v is not None}
    manifest.update(version=2, source="grammar-v1" if args.tiny else revision,
                    tile=tile, configs={a: asdict(c) for a, c in configs.items()})
    meta = folder/"input.json"
    if meta.exists():
        if json.loads(meta.read_text()) != json.loads(json.dumps(manifest)):
            raise ValueError("changed experiment; choose fresh directory")
    elif any(folder.iterdir()):
        raise ValueError("unrelated directory")
    else:
        publish(meta, manifest)
    publish(folder/"preflight.json", preflight(device))
    codec, splits = prepare(folder, args.tiny, tile, 2*(1+max(args.tokens)//tile), args.evalPacks+args.testOffset)
    splits["dev"] = splits["dev"][:args.evalPacks]
    splits["test"] = splits["test"][args.testOffset:]
    digest = hashlib.sha256()
    for file in ("packs.pt", "tokenizer.json"):
        with (folder/file).open("rb") as stream:
            hashlib.file_digest(stream, lambda: digest)
    path = folder/"summary.json"
    report = json.loads(path.read_text()) if path.exists() else dict(
        fingerprint=digest.hexdigest(), rows={}, recipes={}, comparisons={})
    if report["fingerprint"] != digest.hexdigest():
        raise ValueError("changed inputs")
    records = splits["train"]
    plan = endpoints(records, args.tokens)

    def trial(arm, budget, seed, rate, decay):
        key = f"{arm}-{budget}-{seed}-{rate}-{decay}"
        if key in report["rows"]:
            return report["rows"][key]
        if time.monotonic() >= deadline:
            raise TimeoutError("resume with same arguments")
        cfg, steps = configs[arm], plan[budget]
        root = folder/key
        root.mkdir(exist_ok=True)
        codec.save(root/"tokenizer.json")
        signature = dict(packed=True, arm=arm, seed=seed, peakLr=rate, weightDecay=decay,
                         fingerprint=report["fingerprint"])
        model, metrics = train(modelName(arm), root, codec, iter(records), size, steps, 1,
                               512, device, signature, cfg, deadline=deadline, quiet=True)
        cost = sum(packCost(arm, cfg, len(ids)) for ids, _, _ in records[:steps])
        verifyCost(arm, cfg, metrics, cost)
        split = "dev" if seed == 17 else "test"
        held = measureHeld(model, splits[split], cfg.stride, device)
        row = dict(arm=arm, seed=seed, budget=budget, steps=steps, rate=rate, decay=decay,
                   split=split, bpb=held["bpb"], held=held, params=sum(p.numel() for p in model.parameters()),
                   **{k: metrics[k] for k in ("totalTokens", "totalFlops", "totalSeconds",
                                              "trainTps", "peakDeviceMiB", "trainBpb", "totalBytes")})
        if "totalProjectionRows" in metrics:
            row.update(totalProjectionRows=metrics["totalProjectionRows"],
                       totalProjectionFlops=metrics["totalProjectionFlops"],
                       plannedFlops=cost, flopsPerToken=metrics["totalFlops"]/metrics["totalTokens"])
        report["rows"][key] = row
        publish(path, report)
        if args.discardWeights:
            (root/f"{modelName(arm)}.pt").unlink()
        print(key, row["bpb"], flush=True)
        return row

    for budget in plan:
        for arm in arms:
            if fast and budget != args.tokens[0]:
                report["recipes"][f"{arm}-{budget}"] = report["recipes"][f"{arm}-{args.tokens[0]}"].copy()
                continue
            recipe = selectRecipe(lambda rate, decay: trial(arm, budget, 17, rate, decay),
                                  args.rates, args.decays, args.expandRates)
            report["recipes"][f"{arm}-{budget}"] = recipe
            if confirm and recipe["boundary"]:
                publish(path, report)
                raise RuntimeError(f"{arm} at {budget}: dev LR boundary; widen --rates in a fresh directory")
    counts = [row["params"] for row in report["rows"].values()]
    if max(counts) > 1.02*min(counts):
        raise RuntimeError("unmatched parameter counts")
    publish(path, report)
    for seed in args.seeds:
        curves = {arm: [] for arm in arms}
        for budget in plan:
            for arm in arms:
                recipe = report["recipes"][f"{arm}-{budget}"]
                curves[arm].append(trial(arm, budget, seed, recipe["rate"], recipe["decay"]))
        for control in args.controls:
            for arm in args.arms:
                report["comparisons"][f"{control}:{arm}:{seed}"] = crossings(curves[control], curves[arm])
        publish(path, report)
    report["paired"] = {}
    for control in args.controls:
        for arm in args.arms:
            pairs = [report["comparisons"][f"{control}:{arm}:{seed}"] for seed in args.seeds]
            report["paired"][f"{control}:{arm}"] = [
                dict(budget=group[0]["budget"], seeds=len(group),
                     reached=sum(hit["reached"] for hit in group),
                     jointThreeX=sum(hit.get("threeX", False) for hit in group))
                for group in zip(*pairs)]
    publish(path, report)
    return report


if __name__ == "__main__":
    run()
