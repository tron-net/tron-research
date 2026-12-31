"""Matched compute event specialists, one deterministic job at a time."""
import argparse
import itertools
import json
import math
import signal
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .events15 import ARMS, TASKS, episodes, model_for

SEEDS = (15, 115, 215)
JOBS = list(itertools.product(TASKS, SEEDS, ARMS))


def cost(arm, params):
    # Matrix FLOPs per complete training record. No input gradient on sensors.
    t = 16 if arm == "window" else 32
    if arm in ("window", "full"):
        weights = params - 64  # two layer norm scales
        return t * (6 * (weights + 32 * (t + 1)) - 2 * 17 * 32)
    width = 168 if arm == "gru" else 84
    return t * (6 * params - 2 * 17 * width)


def interval(values):
    assert len(values) == 3
    mean = statistics.mean(values)
    half = 4.30265273 * statistics.stdev(values) / math.sqrt(3)
    return [mean, mean - half, mean + half]


def summary(rows):
    for task in (*TASKS, "stable"):
        for gap in sorted({r["gap"] for r in rows}):
            data = {(r["arm"], r["seed"]): r["accuracy"] for r in rows
                    if r["task"] == task and r["gap"] == gap}
            stats = {}
            for arm in (*ARMS, "no_bank", "switch_add", "mute_reward"):
                if (arm, SEEDS[0]) not in data:
                    continue
                scores = [data[arm, s] for s in SEEDS]
                stats[arm] = interval(scores)
                stats["vs_" + arm] = interval([data["tron", s] - data[arm, s] for s in SEEDS])
            controls = ("window", "full", "gru")
            best = max(controls, key=lambda a: stats[a][0])
            win = all(stats["vs_" + a][1] > 0 for a in controls)
            bank = stats["vs_no_bank"][1] > 0
            overwrite = bank and min(stats["vs_" + a][1] for a in ("additive", "switch_add")) > 0
            verdict = "edge" if win and bank else "inconclusive"
            if stats["vs_" + best][2] < 0:
                verdict = "behind"
            yield dict(task=task, gap=gap, best=best, verdict=verdict, stats=stats,
                       mechanism="overwrite" if overwrite else "bank" if bank else "unresolved")


def atomic(path, write):
    tmp = path.with_suffix(".tmp")
    write(tmp)
    tmp.replace(path)


def report(out, records, smoke, pilot):
    lines = ["# Round 15" + (" · CPU plumbing smoke only" if smoke else " · small CPU pilot" if pilot else ""),
             "", "Decision accuracy in %, mean [95% t interval] across three seeds. "
             "Δ in points against the highest mean control. Paired intervals are exploratory, "
             "without selection or multiple comparison adjustment. Gap counts interfering events.",
             "", "| Capability / gap | Tron | Transformer 16 | Transformer full | GRU | Δ | CI | Verdict | Mechanism |",
             "|---|---|---|---|---|---|---|---|---|"]
    cuts = ["", "## Interventions and retraining", "",
            "| Capability / gap | Bank off | Switch to sum | Train sum | Reward muted |",
            "|---|---|---|---|---|"]

    results = list(summary(records))
    for r in results:
        stats = r["stats"]

        def cell(name):
            if name not in stats:
                return "—"
            m, lo, hi = stats[name]
            return f"{100*m:.1f} [{100*lo:.1f}, {100*hi:.1f}]"

        label = f'{r["task"]} / {r["gap"]}'
        d, low, high = stats["vs_" + r["best"]]
        verdict = "smoke" if smoke else r["verdict"]
        lines.append("| " + " | ".join([label, *map(cell, ("tron", "window", "full", "gru")),
                     f'{100*d:+.1f} vs {r["best"]}', f"[{100*low:.1f}, {100*high:.1f}]",
                     verdict, r["mechanism"]]) + " |")
        cuts.append("| " + " | ".join([label, *map(cell, ("no_bank", "switch_add",
                                                          "additive", "mute_reward"))]) + " |")
    lines += cuts + ["", "Edge requires positive lower paired bounds against all three controls "
                     "and bank removal. Overwrite also requires both additive comparisons. "
                     "Interventions use the same trained weights except Train sum. Reversal uses "
                     "logged binary actions with deterministic feedback. No online optimizer steps.",
                     "", "See metrics.jsonl for all paired intervals and per-job training budgets."]
    atomic(out / "summary.jsonl", lambda p: p.write_text("".join(
        json.dumps(r, allow_nan=False) + "\n" for r in results)))
    atomic(out / "metrics.jsonl", lambda p: p.write_bytes(b"".join(
        (out / f"{i}.jsonl").read_bytes() for i in range(len(JOBS))) +
        (out / "summary.jsonl").read_bytes()))
    atomic(out / "CAPABILITIES_R15.md", lambda p: p.write_text("\n".join(lines) + "\n"))


def predict(model, arm, x):
    if arm in ("tron", "additive", "switch_add", "no_bank", "mute_reward"):
        if arm == "mute_reward":
            x = x.clone()
            x[..., -1] = 0
        cut = "additive" if arm in ("additive", "switch_add") else arm
        return model(x, cut=cut)
    return model(x)


@torch.no_grad()
def evaluate(model, task, seed, arm, device, smoke, pilot):
    model.eval()
    modes = [arm]
    if arm == "tron":
        modes += ["no_bank", "switch_add"]
        if task == "reversal":
            modes.append("mute_reward")
    for gap in (0, 16 if smoke else 128):
        batch = 8 if smoke else 64 if pilot else 128
        repeats = 1 if smoke or pilot else 4
        groups = [task, "stable"] if task == "reversal" else [task]
        hits = dict.fromkeys(itertools.product(groups, modes), 0)
        totals = dict.fromkeys(groups, 0)
        for j in range(repeats):
            x, target = episodes(task, seed * 100000 + 90000 + j, batch, device, gap)
            masks = {task: torch.ones_like(target, dtype=torch.bool)}
            if task == "reversal":
                # The first four observations contain one old trial per key.
                old = x[:4, :, 8:10].argmax(-1) ^ (x[:4, :, -1] < 0).long()
                match = (x[-4:, None, :, :8] * x[None, :4, :, :8]).sum(-1)
                stable = (match * old).sum(1) == target
                masks = {"reversal": ~stable, "stable": stable}
            for name, mask in masks.items():
                totals[name] += mask.sum().item()
            for mode in modes:
                logits, state = predict(model, mode, x)
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite logits")
                correct = logits[-4:].argmax(-1) == target
                for name, mask in masks.items():
                    hits[name, mode] += (correct & mask).sum().item()
        for (name, mode), count in hits.items():
            yield dict(kind="eval", task=name, seed=seed, arm=mode, gap=gap,
                       correct=count, decisions=totals[name], accuracy=count / totals[name])


def run(out, resume=False, smoke=False, pilot=False):
    device = "cpu" if smoke or pilot else "cuda"
    if smoke or pilot:
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        raise RuntimeError("L4 required for full run")
    path = out / "latest.pt"
    if resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["smoke"] != smoke or saved["pilot"] != pilot:
            raise ValueError("run mode changed")
    else:
        out.mkdir(parents=True)
        saved = dict(index=0, step=0, smoke=smoke, pilot=pilot)
        atomic(path, lambda p: torch.save(saved, p))
    batch = 8 if smoke or pilot else 64
    budget = cost("tron", 12692) * (3 if smoke else 180 if pilot else 500) * batch
    for index in range(saved["index"], len(JOBS)):
        task, seed, arm = JOBS[index]
        torch.manual_seed(seed)
        model = model_for(arm).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.004)
        params = sum(p.numel() for p in model.parameters())
        if abs(params / 12692 - 1) > .002:
            raise ValueError("parameter match violated")
        per = cost(arm, params) * batch
        steps = round(budget / per)
        if not smoke and abs(steps * per / budget - 1) > .005:
            raise ValueError("training budget mismatch")
        step = saved["step"]
        if step:
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["opt"])
        log = out / f"{index}.jsonl"
        # Restore the exact committed log prefix, dropping any interrupted step.
        history = saved.get("history", [])
        start = time.monotonic()
        last = start

        def checkpoint():
            snapshot = dict(index=index, step=step, smoke=smoke, pilot=pilot, history=history,
                            model=model.state_dict(), opt=opt.state_dict())
            atomic(path, lambda p: torch.save(snapshot, p))
            atomic(log, lambda p: p.write_text("".join(
                json.dumps(r, allow_nan=False) + "\n" for r in history)))

        dirty = False
        try:
            while step < steps:
                x, y = episodes(task, seed * 100000 + step, batch, device)
                logits, _ = predict(model, arm, x)
                loss = F.cross_entropy(logits[-4:].flatten(0, 1), y.flatten())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                dirty = True
                opt.step()
                step += 1
                history.append(dict(kind="train", task=task, seed=seed, arm=arm, step=step,
                                    loss=loss.item(), grad_norm=norm.item(), flops=step * per))
                dirty = False
                if step % 25 == 0 or time.monotonic() - last >= 1200:
                    checkpoint()
                    last = time.monotonic()
            checkpoint()
            atomic(out / f"{index}.pt", lambda p: torch.save(model.state_dict(), p))
            rows = list(evaluate(model, task, seed, arm, device, smoke, pilot))
            meta = dict(kind="budget", task=task, seed=seed, arm=arm, parameters=params,
                        steps=steps, records=batch * steps, target=budget, flops=steps * per,
                        residual=steps * per - budget, seconds_this_attempt=time.monotonic()-start)
            atomic(log, lambda p: p.write_text("".join(json.dumps(r, allow_nan=False) + "\n"
                                                       for r in [meta, *history, *rows])))
            print(index + 1, task, seed, arm, [r["accuracy"] for r in rows], flush=True)
        except BaseException:
            # Never serialize a partially applied optimizer update.
            if not dirty:
                checkpoint()
            raise
        saved = dict(index=index + 1, step=0, smoke=smoke, pilot=pilot)
        atomic(path, lambda p: torch.save(saved, p))
    rows = [json.loads(line) for i in range(len(JOBS))
            for line in (out / f"{i}.jsonl").read_text().splitlines()]
    report(out, [r for r in rows if r["kind"] == "eval"], smoke, pilot)


def stop(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pilot", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    signal.signal(signal.SIGTERM, stop)
    run(**vars(parser.parse_args()))
