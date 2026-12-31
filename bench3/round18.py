"""One mixed-vocabulary checkpoint per arm, size and seed."""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from tron3.event18 import SIZES, VOCABS, Transformer, Tron, fields

from .events17 import batch, stream
from .round17 import evaluate, parse_size

CAPS = tuple(2**i for i in range(1, 11))
OUT = Path("runs/slate-v4/tron-r18-l4")
SEEDS = (18, 118, 218)


def paired_plan(size, arm, smoke=False):
    steps = 240 if smoke else 1200
    with torch.device("meta"):
        ref = Transformer(size)
        m = Tron(size)
    target = spent = 0
    plan = []
    for i in range(steps):
        n = 8
        if i % 12 == 10:
            n = 1001 if i >= steps // 2 else 101
        elif i % 6 == 5 and i + 1 < steps:
            n = 101
        q = 4 if n == 8 else 16
        b = {8: 64, 101: 8, 1001: 6}[n]
        target += b * ref.cost(n, q)
        if arm != "transformer":
            if arm == "short":
                n, q = 8, 4
            b = (target - spent) // m.cost(n, q)
            spent += b * m.cost(n, q)
        # Rotate vocabulary independently of length phase.
        v = VOCABS[(i + i // 12) % 3] if arm != "single" else 16384
        if b:
            plan.append((b, n, q, v))
    return target, plan


def train(model, plan, seed, device):
    rng = np.random.default_rng(seed)
    control = isinstance(model, Transformer)
    lr = (
        0.001 * min(1, (192 / model.width) ** 0.5)
        if control
        else 0.0005 * (600 / model.encode[0].out_features) ** 0.5
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, fused=device == "cuda")
    scores = []
    for i, (b, n, q, v) in enumerate(plan):
        x, query, y = batch(rng, v, b, n, q, device)
        opt.param_groups[0]["lr"] = lr * min(
            1, (i + 1) / min(60, len(plan) // 4), 0.15 + 4 * (1 - i / len(plan))
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(x, query)
            loss = F.cross_entropy(out.flatten(0, 1), y.flatten())
            if not control:
                # Balanced calibration over feedback symbols (2 denotes absence).
                loss = loss + F.binary_cross_entropy_with_logits(
                    model.gate, model.gate.new_tensor([1.0, 1.0, 0.0])
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if n == 8:
            scores.append((out.detach().argmax(-1) == y).float().mean())
    model.eval().requires_grad_(False)
    return torch.stack(scores[-100:]).mean().item()


@torch.inference_mode()
def interventions(m, seed, v, device, smoke):
    b = 3 if smoke else 24
    x, d, q, c, y, _z = stream(60000 + seed, v, b, 10000, device)
    # Same-key unreinforced event after real interference.
    null = c.clone()
    start = (c[..., :8] >= 16).long().argmax(-1, keepdim=True)
    null.scatter_(-1, start + 5, 2)

    def score(s):
        return (m.ask(s, q).argmax(-1) == y).float().mean().item()

    # Avoid large intermediate activations on the widest model.
    s = m.feed(x)
    for block in d.split(512, 1):
        m.feed(block, s)
    result = {"clean": score(s), "gated": score(m.feed(null, s.clone()))}
    m.cut = "open"
    result["ungated"] = score(m.feed(null, s.clone()))
    m.cut = ""
    s[:, 0].bitwise_not_()
    result["repaired"] = score(s)
    m.cut = "raw"
    result["damaged"] = score(s)
    m.cut = ""
    return result


def capacity_metrics(m, x, state):
    result = {"state_bytes": state.numel() * state.element_size() // len(x)}
    if isinstance(m, Tron):
        addresses = m.address(*fields(x)).sort(1).values
        occupied = (
            1 + (addresses[:, 1:] != addresses[:, :-1]).sum(1).float().mean().item()
        )
        result.update(
            bank_rows=m.rows,
            occupied=occupied,
            ceiling=0.125 + 0.875 * occupied / x.size(1),
            min_value_bytes=3 * x.size(1) / 8,
        )
    return result


def run(out, size, arm, seed, smoke, resume):
    path = out / f"{size}-mixed-{arm}-{seed}.jsonl"
    ckpt = path.with_suffix(".pt")
    if path.exists():
        if json.loads(path.read_text().splitlines()[0])["smoke"] != smoke:
            raise ValueError("Separate smoke output required")
        if resume and ckpt.exists():
            return
    device = "cpu" if smoke else "cuda"
    start = time.monotonic()
    torch.manual_seed(seed)
    target, plan = paired_plan(size, arm, smoke)
    m = (Transformer if arm == "transformer" else Tron)(size).to(device)
    recent = train(m, plan, seed, device)
    info = {
        "size": size,
        "arm": arm,
        "seed": seed,
        "smoke": smoke,
        "device": device,
        "params": sum(p.numel() for p in m.parameters()),
        "budget": target,
        "flops": sum(b * m.cost(n, q) for b, n, q, v in plan),
        "steps": len(plan),
        "train_max_gap": max(n - 1 for b, n, q, v in plan),
        "train_accuracy": recent,
        "train_vocabs": sorted({v for b, n, q, v in plan}),
    }
    print(size, arm, seed, "recent training accuracy", recent, flush=True)
    rows = []
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        for v in VOCABS:
            metrics = evaluate(m, seed, v, device, smoke, CAPS, capacity_metrics)
            if arm == "tron":
                next(r for r in metrics if r.get("gap") == 10000).update(
                    interventions(m, seed, v, device, smoke)
                )
                if size == SIZES[0] and not smoke:
                    for count in (256, 2048, 8192):
                        m.rows = count
                        for r in evaluate(
                            m, seed, v, device, smoke, CAPS, capacity_metrics
                        ):
                            r["arm"] = f"rows{count}"
                            metrics.append(r)
                    m.rows = 16384
            rows.extend(
                dict(info, vocab=v, visible_gap=10000 if smoke else 100000, **r)
                for r in metrics
            )
    seconds = time.monotonic() - start
    tmp = path.with_suffix(".tmp")
    torch.save(dict(info, weights=m.state_dict()), tmp)
    tmp.replace(ckpt)
    tmp.write_text("".join(json.dumps(dict(r, seconds=seconds)) + "\n" for r in rows))
    tmp.replace(path)
    print(path, round(seconds, 2), flush=True)


def main():
    from .report18 import report

    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", type=parse_size, choices=SIZES)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.smoke and args.sizes not in (None, [SIZES[0]]):
        p.error("CPU smoke only supports 400k")
    out = args.out or (OUT.with_name("tron-r18-cpu") if args.smoke else OUT)
    out.mkdir(parents=True, exist_ok=True)
    for seed, size in itertools.product(
        SEEDS[:1] if args.smoke else SEEDS,
        args.sizes or (SIZES[:1] if args.smoke else SIZES),
    ):
        for arm in (
            ("transformer", "tron", "short", "single")
            if size == SIZES[0] and not args.smoke
            else ("transformer", "tron")
        ):
            run(out, size, arm, seed, args.smoke, args.resume)
            report(out)


if __name__ == "__main__":
    main()
