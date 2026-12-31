"""Seed-level Student intervals. Publish after every complete job."""

import json
import statistics
from collections import defaultdict

from tron3.event17 import VOCABS

from .round17 import CAPS, GAPS


def estimate(values, scale=100):
    if not values:
        return "—"
    value = f"{statistics.mean(values) * scale:.3g}"
    if len(values) == 3:
        value += f" ± {4.302653 * statistics.stdev(values) * scale / 3**0.5:.3g}"
    return value


def report(out):
    groups = defaultdict(lambda: defaultdict(dict))
    modes = set()
    for path in sorted(out.glob("*-*-*-*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            modes.add(r["smoke"])
            metrics = groups[r["vocab"], r["size"], r["arm"]]
            if "capacity" in r:
                metrics["capacity", r["capacity"]][r["seed"]] = r["accuracy"]
            else:
                for k in (
                    "accuracy",
                    "corrected",
                    "stale",
                    "agreement",
                    "reload",
                    "state_bytes",
                    "ms_event",
                    "params",
                    "flops",
                    "visible_gap",
                    "train_max_gap",
                ):
                    if k in r:
                        metrics[k, r["gap"]][r["seed"]] = r[k]
    if len(modes) > 1:
        raise ValueError("Separate smoke and production output directories")
    lines = [
        "# Round 17" + (" · CPU smoke only" if True in modes else ""),
        "One-shot accuracy (%) by intervening events. Means ± 95% Student t half-widths across three seeds. Partial rows show means only. A dash means unavailable. Chance is 12.5%.",
        "Visible is the longest full gap successfully evaluated. Train is the longest training gap. Corrected and stale measure answers after one correction at 10k. Reload measures accuracy and agreement compares predictions with the original. State bytes count live tensor data per stream. Timing covers all writes and one final read at 10k.",
        "Capacity counts distinct names. At 256 facts the small vocabulary uses all names including training names. Other capacity tests use held-out names.",
    ]
    for vocab in VOCABS:
        lines.append(f"## {vocab} names")
        for title, columns in [
            ("Recall", [(str(g), "accuracy", g, 100) for g in GAPS]),
            (
                "Correction and persistence",
                [
                    (k, k, 10000, scale)
                    for k, scale in (
                        ("corrected", 100),
                        ("stale", 100),
                        ("reload", 100),
                        ("agreement", 100),
                        ("state_bytes", 1),
                        ("ms_event", 1),
                    )
                ],
            ),
            (
                "Training and context",
                [
                    (k, k, 0, 1)
                    for k in ("params", "flops", "train_max_gap", "visible_gap")
                ],
            ),
            ("Capacity", [(str(c), "capacity", c, 100) for c in CAPS]),
        ]:
            table = [
                f"### {title}\n",
                " | ".join(["Size", "Arm", "Seeds"] + [c[0] for c in columns]),
                " | ".join(["---"] * (3 + len(columns))),
            ]
            for (v, s, a), m in sorted(groups.items()):
                if v != vocab:
                    continue
                cells = []
                for _, k, g, scale in columns:
                    vals = list(m[k, g].values())
                    cells.append(
                        str(vals[0])
                        if vals
                        and k
                        in (
                            "params",
                            "flops",
                            "train_max_gap",
                            "visible_gap",
                            "state_bytes",
                        )
                        else estimate(vals, scale)
                    )
                table.append(
                    " | ".join([str(s), a, str(len(m["accuracy", 0]))] + cells)
                )
            lines.append("\n".join(table))
    temp = out / "REPORT_R17.tmp"
    temp.write_text("\n\n".join(lines) + "\n")
    temp.replace(out / "REPORT_R17.md")
