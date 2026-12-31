"""Aggregate over examples within seed, then over independent training seeds."""

import itertools
import json
import math
import statistics
from collections import defaultdict

from .round16 import ARMS, GAPS, OUT, SEEDS, SHOTS, SIZES, TASKS


def aggregate(folder):
    groups = defaultdict(lambda: defaultdict(list))
    for path in sorted(folder.glob("*-*-*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for r in rows:
            size, arm, seed = r["size"], r["arm"], r["seed"]
            if "capacity" in r:
                groups[size, arm, "capacity", r["capacity"], "all"][seed].append(
                    r["accuracy"]
                )
                continue
            for field in (
                "accuracy",
                "corrected",
                "stale",
                "agreement",
                "reload",
                "state_bytes",
            ):
                if field not in r:
                    continue
                for split in (
                    "all",
                    r["task"],
                    r["shots"],
                    f"{r['task']}/{r['shots']}",
                ):
                    groups[size, arm, field, r["gap"], split][seed].append(r[field])
    # Paired differences within the same examples and training seed.
    for (size, arm, field, gap, split), data in list(groups.items()):
        if size != 200000 or arm not in ("add", "mute", "off") or split != "all":
            continue
        if field not in ("accuracy", "corrected", "stale"):
            continue
        ref = groups[size, "tron", field, gap, split]
        for seed in SEEDS:
            groups[size, arm, "delta_" + field, gap, split][seed].append(
                statistics.mean(data[seed]) - statistics.mean(ref[seed])
            )
    summary = {}
    with (folder / "summary.jsonl").open("w") as out:
        for key, data in groups.items():
            size, arm, metric, count, split = key
            vals = [statistics.mean(data[s]) for s in SEEDS]
            mean = statistics.mean(vals)
            half = 4.30265273 * statistics.stdev(vals) / math.sqrt(3)
            out.write(
                json.dumps(
                    {
                        "size": size,
                        "arm": arm,
                        "metric": metric,
                        "tasks" if metric == "capacity" else "gap": count,
                        "split": split,
                        "seeds": vals,
                        "mean": mean,
                        "ci95": [mean - half, mean + half],
                    }
                )
                + "\n"
            )
            summary[key] = (
                f"{100 * mean:.1f} ± {100 * half:.1f}"
                if metric != "state_bytes"
                else str(round(mean))
            )
    return summary


def tables(stats):
    def row(*values):
        print("| " + " | ".join(map(str, values)) + " |")

    def header(*values):
        print()
        row(*values)
        row(*(["---"] * len(values)))

    arms = list(itertools.product(SIZES, ARMS)) + [
        (200000, a) for a in ("add", "mute", "off")
    ]
    print("## Recall by gap and one-event correction at 10k")
    header("Params", "Model", *GAPS, "New", "Old", "Bytes at 10k")
    for size, arm in arms:
        info = json.loads(
            (OUT / f"{size}-16-{arm if arm in ARMS else 'tron'}.jsonl")
            .read_text()
            .splitlines()[0]
        )
        row(
            info["params"],
            arm,
            *(stats[size, arm, "accuracy", g, "all"] for g in GAPS),
            *(
                stats[size, arm, m, 10000, "all"]
                for m in ("corrected", "stale", "state_bytes")
            ),
        )
    print("\n## 200k ablations relative to intact Tron in percentage points")
    header(
        "Change",
        "Recall at 0",
        "Recall at 1k",
        "Recall at 10k",
        "New at 0",
        "Old at 0",
        "New at 10k",
    )
    for cut in ("add", "mute", "off"):
        row(
            cut,
            *(
                stats[200000, cut, "delta_" + field, g, "all"]
                for field, g in (
                    ("accuracy", 0),
                    ("accuracy", 1000),
                    ("accuracy", 10000),
                    ("corrected", 0),
                    ("stale", 0),
                    ("corrected", 10000),
                )
            ),
        )
    print("\n## Capacity by number of distinct tasks")
    ns = (2, 4, 8, 16, 32, 64, 128)
    header("Size", "Model", *ns)
    for size, arm in arms:
        row(size, arm, *(stats[size, arm, "capacity", n, "all"] for n in ns))
    print("\n## Tron by family and shots")
    header("Size", "Model", "Gap", *TASKS, *SHOTS)
    for size, arm in arms:
        if arm in ARMS[1:]:
            continue
        for gap in (0, 10000):
            row(
                size,
                arm,
                gap,
                *(stats[size, arm, "accuracy", gap, k] for k in (*TASKS, *SHOTS)),
            )
    print("\n## Separate one-shot probe at 100k")
    header("Size", *ARMS)
    for size in SIZES:
        row(size, *(stats[size, a, "accuracy", 100000, "all"] for a in ARMS))


if __name__ == "__main__":
    tables(aggregate(OUT / "mixed"))
    protected = aggregate(OUT)
    print("\n## Disjoint-row control at 10k\n")
    print("| Size | Tron | GRU | Window | Full |")
    print("| --- | --- | --- | --- | --- |")
    for size in SIZES:
        print(
            "|",
            size,
            "|",
            " | ".join(protected[size, a, "accuracy", 10000, "all"] for a in ARMS),
            "|",
        )
