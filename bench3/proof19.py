"""Paired interventions, instrumentation and cell-level decisions."""
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .plain19 import predict
from .events19 import generate, reference
from .state19 import EXACT, replay

MODES = ("tron", "snapshot", "live", "restore", "pointer", "eager", "oracle", "transformer")
MINIMUM = dict(joint=.95, preserved=.98, detached=.90, restore_drop=.50,
               snapshot_drop=.50, live_drop=.50)


def score(ep, gold, outputs, costs):
    f = len(ep.leaves)//2
    live = slice(0, f)
    fixed = slice(f, None)
    detached = [ep.leaves.index(i) for i in ep.detached]
    truth = np.asarray(gold)
    pred = np.asarray(outputs["tron"])
    ok = {m: np.asarray(v) == truth for m, v in outputs.items()}
    for m in ("pointer", "eager"):
        if outputs[m] != outputs["tron"]:
            raise AssertionError(f"{m} disagrees")
    if not ok["oracle"].all():
        raise AssertionError("oracle disagrees")
    changed = truth[1:] != truth[:-1]
    correct = ok["tron"]
    joint = correct[:2, live].all(0)
    redirect = costs["tron"]["redirect"]
    result = dict(stale=(pred[1:] == truth[:-1])[changed].mean(),
                  one_row=float(redirect == costs["tron"]["diff"] == 1),
                  gain=joint.sum()/redirect,
                  gain_noise=correct[:3, live].all(0).sum()/redirect,
                  reverted=(pred[0, live] == np.asarray(outputs["restore"])[1, live]).mean())
    for m, hits in ok.items():
        prefix = "" if m == "tron" else m+"_"
        result.update({prefix+"joint": hits[:2, live].all(0).mean(),
                       prefix+"after": hits[1, live].mean(),
                       prefix+"preserved": hits[:, fixed].all(0).mean(),
                       prefix+"detached": hits[2:, detached].all(0).mean(),
                       prefix+"accuracy": hits.mean()})
        result.update({m+"_"+k: v for k, v in costs.get(m, {}).items()})
    for m in ("snapshot", "restore"):
        result[m+"_drop"] = result["after"] - result[m+"_after"]
    result["live_drop"] = correct[1, fixed].mean() - ok["live"][1, fixed].mean()
    result["joint_delta"] = result["joint"] - result["transformer_joint"]
    result["plain_delta"] = result["joint"] - result["plain_joint"]
    return result


def failures(means):
    bad = [k for k, limit in MINIMUM.items() if means[k] < limit]
    if means["stale"] > .05:
        bad.append("stale")
    if means["one_row"] != 1:
        bad.append("one_row")
    return bad


def estimates(rows, seed, draws=10000):
    """Same bootstrap episode multiplicities for all arms and differences."""
    x = np.asarray([list(r.values()) for r in rows], dtype=float)
    n = len(x)
    means = x.mean(0)
    bounds = np.stack([means, means])
    vary = np.ptp(x, axis=0) > 0
    if vary.any():
        rng = np.random.default_rng(seed)
        samples = []
        for start in range(0, draws, 250):
            b = min(250, draws-start)
            indices = rng.integers(n, size=(b, n)) + n*np.arange(b)[:, None]
            counts = np.bincount(indices.ravel(), minlength=b*n).reshape(b, n)
            samples.append(counts @ x[:, vary] / n)
        bounds[:, vary] = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
    return dict(zip(rows[0], means.tolist())), dict(zip(rows[0], bounds.T.tolist()))


def emit(stream, **record):
    if stream:
        stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False)+"\n")


def evaluate(episodes, frozen, split, seed, folder=None, gold_actions=False, draws=10000):
    (actions, table), (baseline, other_table) = frozen[:2]
    plain, history_bytes = predict(frozen[2], episodes, split)
    timings = {m: ([], []) for m in MODES}
    rows = []
    with ExitStack() as stack:
        def log(name):
            if folder:
                Path(folder).mkdir(exist_ok=True, parents=True)
                return stack.enter_context((Path(folder)/(name+".jsonl")).open("w"))
        events, queries, metrics = map(log, ("events", "queries", "episodes"))
        for index, ep in enumerate(episodes):
            gold = reference(ep)
            commands = [e for phase in ep.phases for e in phase if e.a >= 0]
            true = {e: e.value for e in commands}
            decisions = true if gold_actions else {e: actions[e.text(split)] for e in commands}
            control = {e: baseline[e.text(split)] for e in commands}
            emit(events, episode=index, ops=ep.ops, leaves=ep.leaves, detached=ep.detached,
                 phases=[[[e.node, e.value] if e.a < 0 else
                          [e.node, e.a, e.b, e.text(split), e.value, decisions[e], control[e]]
                          for e in phase] for phase in ep.phases])
            outputs, paths, costs = {}, {}, {}
            for mode in MODES:
                choices, matrix = decisions, table
                if mode == "oracle":
                    choices, matrix = true, EXACT
                if mode == "transformer":
                    choices, matrix = control, other_table
                outputs[mode], paths[mode], costs[mode] = replay(
                    ep, choices, matrix, mode, timings[mode])
            outputs["plain"] = plain[index]
            if queries:
                for p, answers in enumerate(gold):
                    for j, answer in enumerate(answers):
                        emit(queries, episode=index, phase=p, node=ep.leaves[j], gold=answer, plain=plain[index][p][j],
                             predictions={m: [outputs[m][p][j], paths[m][p][j]] for m in MODES})
            row = score(ep, gold, outputs, costs)
            rows.append(row)
            emit(metrics, episode=index, **row)
    means, ci = estimates(rows, seed, draws)
    p95 = {m: [float(np.percentile(t, 95))/1000 for t in pair] for m, pair in timings.items()}
    return dict(plain_history_bytes=history_bytes, n=len(rows), mean=means, ci95=ci, p95_us=p95, failures=failures(means))
