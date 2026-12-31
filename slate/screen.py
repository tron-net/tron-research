"""Budgeted Slate v4 screen. CPU mode never opens an external corpus."""

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .data import ByteRent, documents, revision, unpack
from .experiments import grid, modelName, packCost, schedule, verifyCost
from .objective import lossTerms
from .preflight import preflight
from .train import atomicSave, train


def publish(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def generated(shift=0):
    """A delayed dependency mixed with deterministic local transitions."""
    rng = random.Random(42)
    while True:
        raw = bytearray()
        for _ in range(10):
            a, b = rng.randrange(12), rng.randrange(12)
            raw.extend((65+a, 58, 97+b, 61, 65+a+shift, 97+b+shift, 48+(a+b)%10, 59))
        yield bytes(raw)


def echoDocuments():
    """Repeat two random letters after a variable number of distractors."""
    rng = random.Random(97)
    while True:
        raw = bytearray()
        for _ in range(8):
            key = bytes(rng.choices(b"ABCDEFGHIJKL", k=2))
            gap = bytes(rng.choices(b"abcd", k=rng.randint(1, 8)))
            raw.extend(key+b":"+gap+b"="+key+b";")
        yield bytes(raw)


def remapDocuments(longGap=False):
    """Two permuted answers after a variable gap; unique byte ranges identify labels."""
    rng = random.Random(239)
    upper, lower = list(range(78, 90)), list(range(110, 122))
    rng.shuffle(upper)
    rng.shuffle(lower)
    while True:
        raw = bytearray()
        for _ in range(2 if longGap else 8):
            a, b = rng.randrange(12), rng.randrange(12)
            raw.extend((65+a, 97+b))
            raw.extend(rng.choices(b"0123", k=rng.randint(24, 48) if longGap else rng.randrange(5)))
            raw.extend((61, upper[a], lower[b], 59))
        yield bytes(raw)


def prepare(folder, tiny, tile, trainCount, evalCount, fixture="grammar"):
    isRemap = fixture in ("remap", "longRemap")
    if (not isRemap and fixture not in ("grammar", "echo", "shift")) or (not tiny and fixture != "grammar"):
        raise ValueError("alternate fixtures require tiny CPU mode")
    path = folder/"packs.pt"
    tokenizer = folder/"tokenizer.json"
    if path.exists():
        return ByteRent.load(tokenizer), torch.load(path, weights_only=True)
    if tiny:
        source = echoDocuments() if fixture == "echo" else generated(13 if fixture == "shift" else 0)
        if isRemap:
            source = remapDocuments(fixture == "longRemap")
    else:
        source = documents("fineweb")
    seen = set()
    pending = dict(train=[], dev=[], test=[])
    sample, remaining = [], 1024 if tiny else 65536

    def record():
        for raw in source:
            digest = hashlib.sha256(raw).digest()
            if digest not in seen:
                seen.add(digest)
                bucket = digest[0] % 10
                return ("dev" if bucket == 0 else "test" if bucket == 1 else "train"), raw
        raise ValueError("source exhausted")

    while remaining > 0:
        split, raw = record()
        pending[split].append(raw)
        # Every fitting example is itself guaranteed to fit a token pack.
        if split == "train" and len(raw) <= tile:
            sample.append(raw)
            remaining -= len(raw)
    codec = ByteRent.fit(sample, 320 if tiny else 16384)
    codec.save(tokenizer)
    data = {name: [] for name in pending}
    limits = dict(train=trainCount, dev=evalCount, test=evalCount)
    lengths = {name: 0 for name in pending}
    buffers = {name: [] for name in pending}

    def add(name, raw):
        if len(data[name]) >= limits[name] or len(raw) > 24*tile:
            return
        # Keep the same dictionary size, but never merge a remap answer with its cue.
        ids = list(raw) if isRemap else codec.encode(raw)
        if not 0 < len(ids) <= tile:
            return
        if lengths[name]+len(ids) > tile:
            parts = buffers[name]
            tokens = [token for part in parts for token in part]
            data[name].append((tokens, list(map(len, parts)), len(codec.decode(tokens))))
            buffers[name] = []
            lengths[name] = 0
        buffers[name].append(ids)
        lengths[name] += len(ids)

    for name, items in pending.items():
        for raw in items:
            add(name, raw)
    while any(len(data[name]) < limit for name, limit in limits.items()):
        add(*record())
    atomicSave(data, path)
    return codec, data


@torch.inference_mode()
def measureHeld(model, records, stride, device, remap=False):
    nll = tokens = byteCount = 0
    answerNll = answers = 0
    offers = correct = 0
    hasTape = False
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for record in records:
            x, y, layout = unpack(record, stride, device)
            output = model(x, targets=y, layout=layout, targetOnly=True)
            scores = output[0]
            candidates = output[3].get("candidate") if len(output) > 3 else None
            if candidates is not None:
                hasTape = True
                offers += (candidates >= 0).sum().item()
                correct += (candidates == y).sum().item()
            nll -= scores.double().sum().item()
            if remap:
                mask = ((78 <= y) & (y < 90)) | ((110 <= y) & (y < 122))
                answerNll -= scores[mask].double().sum().item()
                answers += mask.sum().item()
            tokens += len(y)
            byteCount += record[2]
    if not math.isfinite(nll):
        raise FloatingPointError("nonfinite evaluation")
    result = dict(tokens=tokens, bytes=byteCount, nll=nll, loss=nll/tokens, bpb=nll/(math.log(2)*byteCount))
    if hasTape:
        result.update(literalOffers=offers, literalCorrect=correct)
    if remap:
        result.update(answerBpb=answerNll/(math.log(2)*answers), answers=answers)
    return result


def auditParameters(model, record):
    """Full parameter-space conflict diagnostic on one tiny training pack."""
    captured = []

    def capture(layer, inputs, output):
        captured.append(output[3])

    handle = model.planes[-1].register_forward_hook(capture)
    try:
        x, y, layout = unpack(record, model.config.stride, "cpu")
        scores = model(x, layout=layout, targets=y, targetOnly=True)[0]
    finally:
        handle.remove()
    terms = lossTerms(captured[0], y, layout.pos == 0, model.config)
    params = list(model.parameters())

    def gradient(term):
        grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                          for g, p in zip(grads, params)])

    base = gradient(-scores.mean())
    report = {}
    for key, term in terms.items():
        grad = gradient(term)
        report[key] = dict(cosine=torch.cosine_similarity(base, grad, dim=0).item(),
                           norm=grad.norm().item(), ceNorm=base.norm().item())
    return report


def computePlan(configs, tile, steps):
    """Common ceiling and enough greedy packs to bracket it for every arm."""
    budget = steps*max(packCost(name, cfg, tile) for name, cfg in configs.items())
    # Adjacent greedy packs contain >tile tokens between them.
    minRate = min(packCost(name, cfg, 1) for name, cfg in configs.items())
    return budget, 2*(1+math.ceil(budget/(tile*minRate)))


def runScreen(argv=None):
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rates", type=float, nargs="+", default=[.0003, .001, .003])
    parser.add_argument("--arms", nargs="+", choices=sorted(grid("tiny")), default=["default", "ce", "fixed"])
    parser.add_argument("--protocol", choices=["flops", "steps"], default="flops")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--seconds", type=int, default=1680)
    args = parser.parse_args(argv)
    if not 0 < args.seconds <= 1680 or args.steps < 1 or any(
            not math.isfinite(lr) or lr <= 0 for lr in args.rates):
        parser.error("invalid rate, steps or budget")
    if args.protocol == "flops" and args.steps < 64:
        parser.error("use at least 64 reference packs for <2% rounding error")
    deadline = start+args.seconds
    torch.set_num_threads(1)
    tiny = args.tiny
    size, device, tile = ("tiny", "cpu", 128) if tiny else ("proxy", "cuda", 2048)
    arms = list(dict.fromkeys(["transformer", "mamba", *args.arms]))
    configs = grid(size)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"summary.json"
    manifest = dict(version="4.2", arms=arms, protocol=args.protocol, steps=args.steps, rates=args.rates,
                    seed=args.seed, tile=tile, source="grammar-v1" if tiny else revision, packed=True,
                    configs={name: asdict(configs[name]) for name in arms})
    manifest = json.loads(json.dumps(manifest))
    metadata = folder/"input.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != manifest:
            raise ValueError("screen changed; choose a fresh output directory")
    elif any(folder.iterdir()):
        raise ValueError("refusing to reuse an unrelated output directory")
    else:
        publish(metadata, manifest)
    checks = preflight(device)
    with (folder/"preflight.jsonl").open("a") as handle:
        print(json.dumps(checks, allow_nan=False), file=handle)

    # Budget independent of the selected interventions, including in split runs.
    budget, count = computePlan(configs, tile, args.steps) if args.protocol == "flops" else (None, args.steps)
    codec, splits = prepare(folder, tiny, tile, count, 4 if tiny else 8)
    digest = hashlib.sha256()
    for file in ("packs.pt", "tokenizer.json"):
        with (folder/file).open("rb") as handle:
            hashlib.file_digest(handle, lambda: digest)
    fingerprint = digest.hexdigest()
    summary = json.loads(path.read_text()) if path.exists() else dict(
        budget=budget, protocol=args.protocol, fingerprint=fingerprint, rows={}, selected={})
    if summary["fingerprint"] != fingerprint:
        raise ValueError("data or tokenizer changed")
    records = splits["train"]
    for arm in arms:
        cfg = configs[arm]
        name = modelName(arm)
        if budget:
            steps, cost = schedule(arm, cfg, records, budget)
            if cost < .98*budget:
                raise RuntimeError("pack rounding exceeds matched-compute tolerance")
        else:
            steps = args.steps
            cost = sum(packCost(arm, cfg, len(ids)) for ids, _, _ in records[:steps])
        for lr in args.rates:
            key = f"{arm}-{lr}"
            if key in summary["rows"]:
                continue
            if time.monotonic() >= deadline:
                raise TimeoutError("screen deadline reached")
            run = folder/key
            run.mkdir(exist_ok=True)
            codec.save(run/"tokenizer.json")
            signature = dict(packed=True, seed=args.seed, peakLr=lr, fingerprint=fingerprint,
                             arm=arm, protocol=args.protocol)
            print(f"{key}: {steps} updates", flush=True)
            model, metrics = train(name, run, codec, iter(records), size, steps, 1, 32, device,
                                   signature, cfg, deadline=deadline, quiet=True)
            actual = verifyCost(arm, cfg, metrics, cost)
            if budget and actual < .98*budget:
                raise RuntimeError("executed tiles fall outside matched-compute tolerance")
            params = sum(p.numel() for p in model.parameters())
            dev = measureHeld(model, splits["dev"], cfg.stride, device)
            test = measureHeld(model, splits["test"], cfg.stride, device)
            row = dict(arm=arm, peakLr=lr, params=params, steps=steps, trainFlops=actual,
                       flopsPerToken=actual/metrics["totalTokens"], dev=dev, heldOut=test,
                       **{k: metrics[k] for k in ("totalTokens", "totalBytes", "totalSeconds",
                                                  "trainBpb", "trainTps", "peakDeviceMiB")})
            if tiny and name == "v4" and not (model.compact or model.event):
                row["parameterAudit"] = auditParameters(model, records[0])
            del model
            summary["rows"][key] = row
            print(json.dumps(row, allow_nan=False), flush=True)
            publish(path, summary)
        summary["selected"][arm] = min((f"{arm}-{lr}" for lr in args.rates),
                                       key=lambda key: summary["rows"][key]["dev"]["bpb"])
        publish(path, summary)
    rows = summary["rows"].values()
    if max(row["params"] for row in rows) > 1.02*min(row["params"] for row in rows):
        raise RuntimeError("unmatched parameter counts")
    print(f"Selected by dev BPB: {summary['selected']}; results: {path}")


if __name__ == "__main__":
    runScreen()
