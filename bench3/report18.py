"""Seed-level Student intervals. Publish after every complete job."""

import json
import statistics
from collections import defaultdict

from tron3.event18 import VOCABS

from .report17 import estimate
from .round17 import GAPS
from .round18 import CAPS


def report(out):
    groups = defaultdict(lambda: defaultdict(dict))
    modes = set()
    for path in sorted(out.glob("*-*-*-*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            modes.add(r["smoke"])
            metrics = groups[r["vocab"], r["size"], r["arm"]]
            if "capacity" in r:
                for field in ("state_bytes", "ceiling"):
                    if field in r:
                        metrics["cap_" + field, r["capacity"]][r["seed"]] = r[field]
                metrics["capacity", r["capacity"]][r["seed"]] = r["accuracy"]
            else:
                for k in (
                    "accuracy",
                    "clean",
                    "gated",
                    "ungated",
                    "repaired",
                    "damaged",
                    "train_accuracy",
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
        "# Round 18" + (" · CPU smoke only" if True in modes else ""),
        "One-shot accuracy (%) by intervening events. Means ± 95% Student t half-widths across three seeds. Partial rows show means only. A dash means unavailable. Chance is 12.5%.",
        "Visible is the longest full gap successfully evaluated. Train is the longest training gap. Corrected and stale measure answers after one correction at 10k. Reload measures accuracy and agreement compares predictions with the original. State bytes count live tensor data per stream. Timing covers all writes and one final read at 10k.",
        "Capacity counts distinct names. At 256 facts the small vocabulary uses all names including training names. Other capacity tests use held-out names.",
    ]
    lines.extend(
        [
            "Short caps Tron training gaps at seven. Single trains only on 16,384 names. Rows folds the same trained product key into a smaller bank. These ablations use 400k parameters.",
            "Gate probe adds an unrewarded same-name conflict after 10k. Ungated accepts it. Repaired and damaged compare majority and first-copy reads after inverting one replica on the clean state.",
            "For N independent eight-way values on known keys the information minimum is 3N bits. The replicated bank spends 48 bits per address, 16× the dense minimum. It guarantees distinct slots for 16,384 names. Folded banks retain U last writes in U occupied slots. Their ideal expected accuracy is (U + (N−U)/8)/N. Compare each capacity row with its ceiling below. Sampling can exceed expectation.",
        ]
    )
    summary = []
    for (v, s, a), metrics in groups.items():
        for (key, index), values in metrics.items():
            vals = list(values.values())
            mean = statistics.mean(vals)
            delta = (
                4.302653 * statistics.stdev(vals) / 3**0.5 if len(vals) == 3 else None
            )
            summary.append(
                {
                    "vocab": v,
                    "size": s,
                    "arm": a,
                    "metric": key,
                    "index": index,
                    "seeds": len(vals),
                    "mean": mean,
                    "ci95_half_width": delta,
                }
            )
            if (
                key == "train_accuracy"
                and index == 0
                and a == "transformer"
                and min(vals) < 0.25
            ):
                lines.append(
                    f"**Training warning** for transformer {s} on {v} names. At least one seed scored below 25% on recent short training episodes. Treat this comparison as inconclusive."
                )
    temp = out / "summary.tmp"
    temp.write_text("".join(json.dumps(item) + "\n" for item in summary))
    temp.replace(out / "summary.jsonl")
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
            (
                "Gate and replica ablations at 10k",
                [
                    (k, k, 10000, 100)
                    for k in ("clean", "gated", "ungated", "repaired", "damaged")
                ],
            ),
            (
                "Recent short training accuracy",
                [("Accuracy", "train_accuracy", 0, 100)],
            ),
            ("Capacity", [(str(c), "capacity", c, 100) for c in CAPS]),
            (
                "Expected collision ceiling (%)",
                [(str(c), "cap_ceiling", c, 100) for c in CAPS],
            ),
            ("Capacity state bytes", [(str(c), "cap_state_bytes", c, 1) for c in CAPS]),
        ]:
            table = [
                f"### {title}\n",
                " | ".join(["Size", "Arm", "Seeds"] + [c[0] for c in columns]),
                " | ".join(["---"] * (3 + len(columns))),
            ]
            for (v, s, a), m in sorted(groups.items()):
                if v != vocab:
                    continue
                if title.startswith("Gate") and a != "tron":
                    continue
                if title.startswith("Expected") and a == "transformer":
                    continue
                cells = []
                for _, k, g, scale in columns:
                    vals = list(m[k, g].values())
                    cells.append(
                        str(vals[0])
                        if vals
                        and k
                        in (
                            "cap_state_bytes",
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
    temp = out / "REPORT_R18.tmp"
    temp.write_text("\n\n".join(lines) + "\n")
    temp.replace(out / "REPORT_R18.md")
