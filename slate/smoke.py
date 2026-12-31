"""Run the matched screen sequentially on one device."""

import argparse
import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from .benchmark import benchmark
from .data import ByteRent, documents, packs, revision, sampleBytes, tiles
from .diagnose import checkInitial
from .ledger import ledger
from .model import sizes
from .probes import probe
from .train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="offline CPU screen")
    parser.add_argument("--local", type=Path, help="one document per binary line")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--tile", type=int)
    parser.add_argument("--accumulate", type=int)
    parser.add_argument("--sampleBytes", type=int)
    parser.add_argument("--saveEvery", type=int, default=16)
    parser.add_argument("--distances", type=int, nargs="+")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--benchSteps", type=int, default=5)
    parser.add_argument("--sweeps", type=int, choices=[1, 2], default=2)
    parser.add_argument("--semanticWeight", type=float, default=.01)
    parser.add_argument("--auxScale", type=float, default=1.)
    parser.add_argument("--readoutStd", type=float, default=.35)
    for option in ("packed", "compile", "benchmark", "targetOnly", "literal", "semantic",
                   "fastScan", "fastSettle", "fastMemory"):
        parser.add_argument("--"+option, action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    tiny = args.tiny
    size = "tiny" if tiny else "proxy"
    device = "cpu" if tiny else "cuda"
    torch.set_num_threads(1)
    if not tiny and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("expected a BF16 CUDA device; use --tiny for an offline CPU run")
    for key, default in dict(steps=4 if tiny else 32, tile=32 if tiny else 2048,
                             accumulate=2, sampleBytes=512 if tiny else 65536,
                             packed=not tiny, compile=not tiny, benchmark=not tiny,
                             targetOnly=True, literal=True, semantic=True, fastScan=True,
                             fastSettle=True, fastMemory=True,
                             distances=[16, 96] if tiny else [128, 2048, 16384, 262144]).items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if min(args.steps, args.tile, args.accumulate, args.sampleBytes, args.trials,
           args.saveEvery, args.benchSteps, *args.distances) < 1:
        parser.error("all numeric options must be positive")
    config = replace(sizes[size], **{key: getattr(args, key) for key in (
        "readoutStd", "sweeps", "semanticWeight", "auxScale", "literal", "semantic",
        "fastScan", "fastSettle", "fastMemory")})
    # Reject miscalibration before touching data, metrics or checkpoints.
    initialLoss = checkInitial(config)
    folder = args.out or Path("runs")/"slate-fixed"/size
    folder.mkdir(parents=True, exist_ok=True)
    source = "synthetic" if tiny else "fineweb"
    sourceId = "inline-v1" if tiny else revision
    if args.local:
        source = str(args.local.resolve())
        with args.local.open("rb") as handle:
            sourceId = hashlib.file_digest(handle, "sha256").hexdigest()
    manifest = dict(source=source, sourceId=sourceId, tile=args.tile, sampleBytes=args.sampleBytes,
                    packed=args.packed)
    path = folder/"tokenizer.json"
    metadata = folder/"input.json"
    start = time.monotonic()
    if path.exists():
        if json.loads(metadata.read_text()) != manifest:
            parser.error("input configuration changed; choose another --out")
        codec = ByteRent.load(path)
    else:
        codec = ByteRent.fit(sampleBytes(source, args.sampleBytes), config.vocab)
        metadata.write_text(json.dumps(manifest))
        codec.save(path)
    print(f"{size}: {len(codec.pieces)} IDs, tokenizer {time.monotonic()-start:.2f}s", flush=True)

    if args.benchmark:
        benchmark(config, args.tile, args.benchSteps, device, args.compile, folder/"benchmark.jsonl")
    summaryPath = folder/"summary.json"
    summary = json.loads(summaryPath.read_text()) if summaryPath.exists() else {}
    if summary:
        (folder/f"summary-{time.time_ns()}.json").write_text(json.dumps(summary, indent=2))
    for name in ("slate", "transformer", "mamba"):
        start = time.monotonic()
        stream = (packs if args.packed else tiles)(documents(source), codec, args.tile)
        model, metrics = train(name, folder, codec, stream, size, args.steps, args.accumulate,
                               args.saveEvery, device, manifest, config, args.compile, args.targetOnly)
        stream.close()
        training = time.monotonic()-start
        params = sum(p.numel() for p in model.parameters())
        if abs(params/ledger(config)["params"]-1) > .02:
            raise RuntimeError(f"{name} unmatched: {params}")
        rows = probe(model, args.distances, args.trials, min(args.tile, 512), device)
        summary[name] = dict(params=params, metrics=metrics, probes=rows, slateInitialLM=initialLoss,
                             trainSecondsThisInvocation=training, torchVersion=str(torch.__version__),
                             device=torch.cuda.get_device_name() if not tiny else "cpu")
        temp = folder/"summary.tmp"
        temp.write_text(json.dumps(summary, indent=2, allow_nan=False))
        temp.replace(summaryPath)
        del model
    print(f"Combined results: {folder/'summary.json'}")


if __name__ == "__main__":
    main()
