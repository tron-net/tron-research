"""One restartable file per paired experiment."""

import argparse
import io
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from tron3.event16 import SIZES, Control, D, Tron

from .events16 import SHOTS, TASKS, capacity, stream, train_batch

SEEDS = (16, 116, 216)
ARMS = ("tron", "gru", "window", "full")
GAPS = (0, 100, 1000, 10000)
OUT = Path("runs/slate-v4/tron-r16-cpu")


def cost(m):
    w = m.width
    if isinstance(m, Tron):
        return 8 * (4 * D + 12 * w) * m.encode[0].out_features + 6 * w * (D + w + 8)
    if m.arm == "gru":
        return 9 * (12 * D * w + 18 * w * w) + 48 * w
    return 36 * D * w + 6 * (
        20 * w * w + 2 * w * m.core.linear1.out_features + 18 * w + 8 * w
    )


def train(m, seed, steps, budget, device):
    r = np.random.default_rng(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003)
    for i in range(steps):
        b = round((i + 1) * budget / cost(m)) - round(i * budget / cost(m))
        x, q, y = train_batch(r, b, device)
        loss = F.cross_entropy(m(x, q)[:, 0], y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return m.eval().requires_grad_(False)


@torch.inference_mode()
def evaluate(m, arm, seed, reps, device, mixed=False):
    rows = []
    x, d, c, q, y, z = stream(50000 + seed, reps, GAPS[-1], device, mixed)
    state = m.feed(x, None, arm)
    prev = 0
    for gap in GAPS:
        if gap:
            state = m.feed(d[:, prev:gap], state, arm)
        prev = gap
        pred = m.ask(state, q)[:, 0].argmax(-1)
        buf = io.BytesIO()
        torch.save(state, buf)
        buf.seek(0)
        loaded = torch.load(buf, weights_only=True)
        restored = m.ask(loaded, q)[:, 0].argmax(-1)
        updated = m.ask(m.feed(c, loaded, arm), q)[:, 0].argmax(-1)
        values = torch.stack(
            (pred == y, restored == y, restored == pred, updated == z, updated == y)
        )
        scores = values.float().view(5, reps, 3, 4).mean(1).cpu().numpy()
        for i, j in itertools.product(range(3), range(4)):
            rows.append(
                dict(
                    gap=gap,
                    task=TASKS[i],
                    shots=SHOTS[j],
                    n=reps,
                    state_bytes=state.numel() * state.element_size() // len(x),
                    **dict(
                        zip(
                            ("accuracy", "reload", "agreement", "corrected", "stale"),
                            map(float, scores[:, i, j]),
                        )
                    ),
                )
            )
    x, q, y = capacity(60000 + seed, 4 * reps, device)
    for n in (2, 4, 8, 16, 32, 64, 128):
        state = m.feed(x[:, :n], None, arm)
        ok = m.ask(state, q[:, :n]).argmax(-1) == y[:, :n]
        rows.append(
            {"capacity": n, "n": ok.numel(), "accuracy": ok.float().mean().item()}
        )
    return rows


def run(out, size, seed, arm, device, steps, reps, mixed=False):
    path = out / f"{size}-{seed}-{arm}.jsonl"
    if path.exists():
        old = json.loads(path.read_text().splitlines()[0])
        assert old.get("mixed", False) == mixed
        assert (old["steps"], old["reps"], old["device"]) == (steps, reps, device)
        return
    start = time.monotonic()
    torch.manual_seed(seed)
    m = (Tron(size) if arm == "tron" else Control(size, arm)).to(device)
    budget = 24 * size * 40
    train(m, seed, steps, budget, device)
    info = {
        "size": size,
        "seed": seed,
        "params": sum(p.numel() for p in m.parameters()),
        "steps": steps,
        "mixed": mixed,
        "reps": reps,
        "device": device,
        "flops": cost(m) * round(steps * budget / cost(m)),
    }
    rows = []
    if arm == "tron":
        with torch.inference_mode():
            x, _, _, q, y, _ = stream(seed + 90000, 16, 1, device)
            info["validation"] = (
                (m.ask(m.feed(x), q)[:, 0].argmax(-1) == y).float().mean().item()
            )
        torch.save(
            {"size": size, "weights": m.state_dict(), "seed": seed},
            path.with_suffix(".pt"),
        )
    cuts = [arm] + (["add", "mute", "off"] if arm == "tron" and size == 200000 else [])
    for cut in cuts:
        rows.extend(
            dict(**info, arm=cut, **v)
            for v in evaluate(m, cut, seed, reps, device, mixed=mixed)
        )
    elapsed = time.monotonic() - start
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(dict(**v, seconds=elapsed)) + "\n" for v in rows))
    tmp.replace(path)
    print(path, round(elapsed, 2), info.get("validation"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=640)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--mixed", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    for size, seed, arm in itertools.product(SIZES, SEEDS, ARMS):
        run(args.out, size, seed, arm, args.device, args.steps, args.reps, args.mixed)
    files = [
        args.out / f"{s}-{k}-tron.jsonl" for s, k in itertools.product(SIZES, SEEDS)
    ]
    best = max(
        files, key=lambda f: json.loads(f.read_text().splitlines()[0])["validation"]
    )
    (args.out / "best.pt").write_bytes(best.with_suffix(".pt").read_bytes())
    print("best", best)
