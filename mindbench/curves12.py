"""Equal-token learning curves on FineWeb and a small, repeating code corpus."""
from array import array
import hashlib
from itertools import islice
import math
from pathlib import Path
import random
import statistics
import sysconfig
from time import monotonic
import tokenize

import torch

from mind.model import Transformer, TronChat
from .evaluate import bpb
from .run import Learner
from .streams import documents


def stdlib():
    # Exclude installed packages, including distributions on Debian systems.
    root = Path(sysconfig.get_path("stdlib"))
    files = sorted(root.glob("*.py"))
    for child in sorted(root.iterdir()):
        if (child / "__init__.py").is_file() and child.name not in ("site-packages", "dist-packages"):
            files.extend(sorted(child.rglob("*.py")))
    random.Random(11).shuffle(files)
    for path in files:
        if path.stat().st_size >= 1024:
            with tokenize.open(path) as f:
                yield f.read().encode()


def corpus(domain, toy):
    if toy:
        return (f"{domain} document {i} with unique text.\n".encode() for i in range(12))
    return documents("fineweb") if domain == "web" else stdlib()


def prepare(ctx, domain, codec, budget):
    source = iter(corpus(domain, ctx.toy))
    held = list(islice(source, 2 if ctx.toy else 32))
    blocked = set(held)
    tape = array("i")
    start = log = monotonic()
    for doc in source:
        if doc in blocked:
            continue
        tape.extend(codec.encode(doc.decode()))
        tape.append(codec.end)
        if len(tape) >= budget+1:
            break
        if monotonic()-log > 30:
            ctx.progress(f"encode {domain} (max tokens)", len(tape), budget+1, start)
            log = monotonic()
    if not held or not tape or (domain == "web" and len(tape) <= budget):
        raise ValueError(f"Insufficient {domain} data")
    base = min(budget+1, len(tape))
    # Periodic narrow data measures repeated exposure, not 30M distinct tokens.
    tape = (tape * math.ceil((budget+1)/base))[:budget+1]
    info = dict(held_documents=len(held), source_tokens_used=base,
                training_sha256=hashlib.sha256(tape).hexdigest(),
                held_sha256=hashlib.sha256(b"\x00".join(held)).hexdigest())
    return torch.frombuffer(tape, dtype=torch.int32), held, info


def rows(domain, points):
    output = []
    previous = None
    for tokens, records in points.items():
        values = [[r[name]["bpb"] for r in records] for name in ("tron", "transformer")]
        means = list(map(statistics.mean, values))
        notes = "seeds " + ", ".join(str(r["seed"]) for r in records)
        if len(records) > 1:
            notes += ", sample SD " + " / ".join(f"{statistics.stdev(v):.4g}" for v in values)
        if domain == "python":
            notes += ", cycling stdlib"
        delta = records[0]["tron"]["bpb"] - records[0]["transformer"]["bpb"]
        if previous is not None and previous*delta < 0:
            notes += ", seed 11 lead changed since preceding budget"
        previous = delta
        output.append(dict(probe=f"{domain} at {tokens:,} tokens (BPB)", tron=means[0],
                           transformer=means[1], higher=False, notes=notes))
    return output


def train(ctx, domain, configs, codec, budgets):
    tape, held, info = prepare(ctx, domain, codec, budgets[-1])
    points = {}
    length = configs[0].context
    batch = 2 if ctx.toy else 8
    name = f"curves_{domain}"
    # Report the rest of the curve suite at the measured paired rate.
    completed = 0
    total = budgets[-1]+budgets[2]
    training_start = monotonic()
    for seed, milestones in ((11, budgets), (29, budgets[:3])):
        learners = []
        for cls, cfg, arm in zip((TronChat, Transformer), configs, ("tron", "transformer")):
            torch.manual_seed(seed)
            learner = Learner(cls(cfg).to(ctx.device), arm)
            learner.begin("web")
            learners.append(learner)
        info["costs"] = ctx.match(*(l.model for l in learners), length)
        start = last_log = last_save = monotonic()
        count = 0
        billed = {l.name: 0 for l in learners}

        def snapshot():
            for l in learners:
                ctx.save(f"{name}_{seed}_{l.name}", l.model, l.stats["steps"])

        for target in milestones:
            while count < target:
                # Split a short remainder over two updates rather than taking
                # a high-variance Adam step on as few as 64 tokens.
                remaining = target-count
                n = min(length*batch, remaining)
                if 0 < remaining-n < n//2:
                    n = remaining//(2*batch)*batch
                x, y = (tape[i:i+n].view(batch, -1).T.contiguous() for i in (count, count+1))
                for learner in learners:
                    amount = learner.metrics["flops_per_token"]
                    if isinstance(learner.model, Transformer):
                        cfg = learner.model.cfg
                        amount -= 6*cfg.width*cfg.layers*(cfg.context-len(x))
                    billed[learner.name] += n*amount
                    learner.update((x, y), count/budgets[-1])
                count += n
                now = monotonic()
                if now-last_save >= 270:
                    snapshot()
                    last_save = now
                if count == target or now-last_log >= 30 or count == length*batch:
                    ctx.progress(f"{domain} seed={seed} paired tokens", count, milestones[-1], start)
                    ctx.progress("remaining curve tokens (excludes future data prep)",
                                 completed+count, total*(2 if domain == "web" else 1), training_start)
                    last_log = now
            if monotonic()-last_save >= 240:
                snapshot()
                last_save = monotonic()
            result = dict(seed=seed, steps=learners[0].stats["steps"])
            if not ctx.toy and abs(billed["tron"]/billed["transformer"]-1) > .05:
                raise ValueError(f"Unmatched training FLOPs {billed}")
            for learner in learners:
                if learner.stats["tokens"] != target:
                    raise RuntimeError("Unpaired token budgets")
                score = bpb(learner.model, codec, held)
                if not math.isfinite(score["bpb"]):
                    raise FloatingPointError(name)
                learner.model.train()
                result[learner.name] = dict(**score, training_flops=billed[learner.name],
                                            train_seconds=learner.stats["wall_seconds"])
            points.setdefault(target, []).append(result)
            ctx.emit(name, rows(domain, points), dict(**info, points=points))
        snapshot()
        completed += count
        del learner, learners


def run(ctx):
    tron, control, codec = ctx.pair("web")
    configs = tron.cfg, control.cfg
    del tron, control
    budgets = (64, 128, 192, 256) if ctx.toy else tuple(
        n * 1_000_000 for n in (1, 3, 6, 10, 20, 30))
    for domain in ("web", "python"):
        train(ctx, domain, configs, codec, budgets)
