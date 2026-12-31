"""Restartable, compute-paired teach-then-remember benchmark."""

import argparse
import io
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from tron3.event17 import SIZES, VOCABS, Transformer, Tron

from .events17 import batch, capacity, stream

ARMS = ("tron", "transformer")
SEEDS = (17, 117, 217)
GAPS = (0, 100, 1000, 10000, 100000)
CAPS = tuple(2**i for i in range(1, 10))
OUT = Path("runs/slate-v4/tron-r17-l4")


def schedule(steps, smoke):
    if smoke:
        return [(16, 8, 4), (4, 101, 8), (1, 1001, 8)]
    plan = []
    for i in range(1, steps + 1):
        if i % 200 == 0:
            item = (1, 100001, 16)
        elif i % 32 == 0:
            item = (1, 10001, 16)
        elif i % 8 == 0:
            item = (1, 1001, 16)
        elif i % 4 == 0:
            item = (8, 101, 16)
        else:
            item = (64, 8, 4)
        plan.append(item)
    return plan


def paired_plan(size, vocab, smoke):
    plan = schedule(1600, smoke)
    with torch.device("meta"):
        ref = Transformer(size, vocab)
        unit = Tron(size, vocab).cost(8)
    budget = sum(b * ref.cost(n, q) for b, n, q in plan)
    count = budget // unit
    groups = [
        ((i + 1) * count // len(plan) - i * count // len(plan), 8, 1)
        for i in range(len(plan))
    ]
    return budget, {"transformer": plan, "tron": groups}


def train(model, plan, vocab, seed, device):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=0.001 if isinstance(model, Transformer) else 0.003,
        fused=device == "cuda",
    )
    for b, n, q in plan:
        x, query, y = batch(rng, vocab, b, n, q, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = F.cross_entropy(model(x, query).flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model.eval().requires_grad_(False)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def evaluate(m, seed, vocab, device, smoke, caps=CAPS, capacity_metrics=None):
    rows = []
    # Run the longest probe one lane at a time to bound peak activation memory.
    for gaps, b, reps in [(GAPS[:4], 3 if smoke else 6, 1 if smoke else 4)] + (
        [] if smoke else [((100000,), 1, 3)]
    ):
        totals = {g: [] for g in gaps}
        for rep in range(reps):
            x, d, q, c, y, z = stream(
                50000 + seed + rep * 1000 + gaps[-1],
                vocab,
                b,
                gaps[-1],
                device,
                offset=rep,
            )
            state = None
            prev = 0
            elapsed = 0
            for gap in gaps:
                block = x if gap == 0 else d[:, prev:gap]
                if state is None and gap:
                    block = torch.cat((x, block), 1)
                sync(device)
                start = time.perf_counter()
                state = m.feed(block, state)
                sync(device)
                elapsed += time.perf_counter() - start
                start = time.perf_counter()
                pred = m.ask(state, q).argmax(-1)
                sync(device)
                duration = elapsed + time.perf_counter() - start
                item = {
                    "accuracy": (pred == y).float().mean().item(),
                    "ms_event": 1000 * duration / (b * (gap + 1)),
                    "state_bytes": state.numel() * state.element_size() // b,
                }
                if gap == 10000:
                    buf = io.BytesIO()
                    torch.save(state, buf)
                    buf.seek(0)
                    loaded = torch.load(buf, weights_only=True)
                    restored = m.ask(loaded, q).argmax(-1)
                    updated = m.ask(m.feed(c, loaded), q).argmax(-1)
                    item.update(
                        agreement=(restored == pred).float().mean().item(),
                        reload=(restored == y).float().mean().item(),
                        corrected=(updated == z).float().mean().item(),
                        stale=(updated == y).float().mean().item(),
                    )
                totals[gap].append(item)
                prev = gap
        for gap, items in totals.items():
            rows.append(
                dict(
                    gap=gap,
                    n=b * reps,
                    **{k: sum(a[k] for a in items) / reps for k in items[0]},
                )
            )
    for count in caps:
        if count > vocab:
            continue
        x, q, y = capacity(60000 + seed, vocab, 1 if smoke else 4, count, device)
        memory = m.feed(x)
        ok = m.ask(memory, q).argmax(-1) == y
        rows.append(
            {
                "capacity": count,
                "n": ok.numel(),
                "accuracy": ok.float().mean().item(),
                **(capacity_metrics(m, x, memory) if capacity_metrics else {}),
            }
        )
    return rows


def run(out, size, vocab, arm, seed, device, smoke, resume):
    path = out / f"{size}-{vocab}-{arm}-{seed}.jsonl"
    ckpt = path.with_suffix(".pt")
    config = {
        "size": size,
        "vocab": vocab,
        "arm": arm,
        "seed": seed,
        "device": device,
        "smoke": smoke,
    }
    if path.exists():
        old = json.loads(path.read_text().splitlines()[0])
        if any(old[k] != v for k, v in config.items()):
            raise ValueError(f"Incompatible run in {path}")
        if resume and ckpt.is_file():
            return
        path.unlink()
    start = time.monotonic()
    torch.manual_seed(seed)
    budget, plans = paired_plan(size, vocab, smoke)
    plan = plans[arm]
    m = (Tron if arm == "tron" else Transformer)(size, vocab).to(device)
    train(m, plan, vocab, seed, device)
    rows = evaluate(m, seed, vocab, device, smoke)
    info = dict(
        **config,
        params=sum(p.numel() for p in m.parameters()),
        bank_rows=getattr(m, "rows", None),
        steps=len(plan),
        budget=budget,
        flops=sum(b * m.cost(n, q) for b, n, q in plan),
        train_max_gap=max(n for _, n, _ in plan) - 1,
        visible_gap=max(r.get("gap", 0) for r in rows),
        seconds=time.monotonic() - start,
    )
    tmp = path.with_suffix(".tmp")
    torch.save(dict(**info, weights=m.state_dict()), tmp)
    tmp.replace(ckpt)
    tmp.write_text("".join(json.dumps(dict(**info, **r)) + "\n" for r in rows))
    tmp.replace(path)
    print(path, round(info["seconds"], 2), flush=True)


def parse_size(s):
    s = s.lower()
    return int(s[:-1]) * {"k": 1000, "m": 1000000}[s[-1]] if s[-1] in "km" else int(s)


def main():
    from .report17 import report

    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", type=parse_size, choices=SIZES)
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke and args.sizes not in (None, [SIZES[0]]):
        p.error("smoke only supports 200k")
    sizes = args.sizes or (SIZES[:1] if args.smoke else SIZES)
    out = args.out or (OUT.with_name("tron-r17-cpu") if args.smoke else OUT)
    device = "cpu" if args.smoke else "cuda"
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    for size, vocab, seed, arm in itertools.product(
        sizes, VOCABS, SEEDS[:1] if args.smoke else SEEDS, ARMS
    ):
        run(out, size, vocab, arm, seed, device, args.smoke, args.resume)
        report(out)


if __name__ == "__main__":
    main()
