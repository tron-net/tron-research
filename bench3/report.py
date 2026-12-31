"""Render the Round 13 results report from a metrics dictionary.

The renderer is deliberately defensive: every section is derived from the
metrics mapping, and missing sections are shown as unavailable rather than
inventing numbers.  Toy smoke runs are labelled prominently and never make
model-quality claims.
"""
from __future__ import annotations

import math


def _get(mapping, *keys, default=None):
    current = mapping
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _num(value):
    """Readable scalar without losing exact integer digits."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nonfinite"
        if value == 0:
            return "0"
        magnitude = abs(value)
        if magnitude >= 1000:
            return str(value)
        return f"{value:.6g}"
    return str(value)


def _signed(value):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return f"{value:+d}"
    if isinstance(value, float) and math.isfinite(value):
        return f"{value:+.6g}"
    return str(value)


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        cells = []
        for cell in row:
            text = str(cell).replace("|", "\\|").replace("\n", " ")
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _ledger_section(metrics, out):
    ledger = metrics.get("ledger")
    if not isinstance(ledger, dict):
        # Accept a few common flat layouts used by tests and callers.
        ledger = {}
        if "target_total_flops" in metrics:
            ledger = metrics
    if not ledger:
        out.extend(["## Equal-compute ledger", "",
                    "No FLOP ledger was recorded.", ""])
        return
    out.extend(["## Equal-compute ledger", ""])
    f = ledger.get("flops_per_token")
    target = ledger.get("target_total_flops")
    quoted = ledger.get("quoted") or {}
    requested = ledger.get("requested") or {}
    actual = ledger.get("actual") or {}
    historical = ledger.get("historical") or ledger.get("history") or {}
    residuals = ledger.get("residuals") or {}
    ratios = ledger.get("ratios") or {}
    method = ledger.get("flops_method", _get(metrics, "flops_method"))
    out.append(f"- FLOPs method: `{method}`")
    out.append(f"- Training estimate per input token F: {_num(f)}")
    out.append(f"- Target total N: {_num(target)}")
    if quoted:
        note = quoted.get("note", "quoted stage figures are rounded")
        out.append(f"- Quoted stage amounts: web {_num(quoted.get('web_flops'))}, "
                   f"chat {_num(quoted.get('chat_flops'))}, sum "
                   f"{_num(quoted.get('total_flops'))} ({note}).")
    out.append("")
    rows = []
    for name, group in (("requested", requested), ("actual", actual),
                        ("historical", historical)):
        if not group:
            continue
        for stage in ("web", "chat", "total"):
            if f"{stage}_tokens" in group or f"{stage}_flops" in group:
                rows.append((name, stage, _num(group.get(f"{stage}_tokens")),
                             _num(group.get(f"{stage}_flops"))))
    out.extend(_table(["ledger", "stage", "input tokens", "training FLOPs"], rows))
    out.append("")
    if residuals:
        out.extend(_table(["signed residual", "FLOPs"],
                          [("`" + str(k) + "`", _signed(v))
                           for k, v in residuals.items()]))
        out.append("")
    if ratios:
        out.extend(_table(["ratio", "value"],
                          [("`" + str(k) + "`", _num(v))
                           for k, v in ratios.items()]))
        out.append("")
    checks = ledger.get("checks") or {}
    if checks:
        out.extend(_table(["constraint", "value"],
                          [("`" + str(k) + "`", _num(v))
                           for k, v in checks.items()]))
        out.append("")
    any_residual = any(isinstance(v, (int, float)) and v != 0
                       for v in residuals.values())
    exact = bool(checks.get("exact_total_unrounded"))
    if any_residual or not exact:
        out.append("The observed ledger carries the signed residuals shown above. "
                   "Exact unrounded equality to the target or quoted stage amounts "
                   "is **not** claimed when a residual is nonzero; the published "
                   "constraints are the half-token total tolerance and the "
                   "1e12+F tolerance per stage.")
    else:
        out.append("All recorded totals equal their stated integer targets.")
    if checks.get("enforced") is False or metrics.get("toy"):
        out.append("These ledger constraints were not enforced for this run: "
                   "it is a toy smoke fixture and makes no equal-compute claim.")
    out.append("")


def _tokens_section(metrics, out):
    ledger = metrics.get("ledger") or {}
    training = metrics.get("training") or {}
    tron = _get(training, "tron", default={}) or {}
    control = _get(training, "control", default={}) or {}
    pre = metrics.get("preflight") or {}
    out.extend(["## Matched tokens, stage mix and costs", ""])
    if metrics.get("control_note"):
        out.extend([str(metrics["control_note"]), ""])
    rows = []
    requested = ledger.get("requested") or {}
    actual = ledger.get("actual") or {}
    historical = ledger.get("historical") or {}
    stage_mix = tron.get("stage_mix") or {}
    for label, group in (("requested default", requested),
                         ("primary actual", actual),
                         ("historical old control", historical),
                         ("primary stage mix", stage_mix)):
        if group:
            rows.append((label, _num(group.get("web_tokens")),
                         _num(group.get("chat_tokens")),
                         _num(group.get("total_tokens"))))
    out.extend(_table(["budget/schedule", "web tokens", "chat tokens", "total tokens"],
                      rows))
    out.append("")
    cost_rows = []
    for name, model in (("Tron v3", tron), ("transformer", control)):
        cost_rows.append((name, _num(model.get("parameters")),
                          _num(model.get("flops_per_token")),
                          _num(model.get("tokens")),
                          _num(model.get("training_flops")),
                          _num(model.get("wall_seconds"))))
    out.extend(_table(["model", "parameters", "FLOPs/token", "tokens trained",
                       "estimated training FLOPs", "seconds"], cost_rows))
    out.append("")
    if pre:
        hold = pre.get("holdout") or {}
        if hold:
            out.append("Held-out sets and recorded hashes:")
            out.append("")
            out.extend(_table(["item", "count/bytes", "sha256"],
                              [("web documents", _num(hold.get("held_web_docs")),
                                str(hold.get("held_web_sha256", "n/a"))[:16]),
                               ("web bytes/tokens",
                                f"{_num(hold.get('held_web_bytes'))} / "
                                f"{_num(hold.get('held_web_tokens'))}",
                                "n/a"),
                               ("chat replies", _num(hold.get("held_chat_replies")),
                                str(hold.get("held_chat_sha256", "n/a"))[:16]),
                               ("chat bytes/tokens",
                                f"{_num(hold.get('held_chat_bytes'))} / "
                                f"{_num(hold.get('held_chat_tokens'))}",
                                "n/a")]))
            out.append("")
        drift = pre.get("drift_limits")
        if drift:
            out.append("Drift checks: " + ", ".join(
                f"{k}={_num(v)}" for k, v in drift.items()) + ".")
            out.append("")


def _screen_section(metrics, out):
    screen = metrics.get("screen") or {}
    arms = screen.get("arms") or {}
    out.extend(["## Retrained screen ablation", ""])
    if not arms:
        out.extend(["No retrained screen results were recorded.", ""])
    else:
        rows = []
        for name, arm in arms.items():
            if not isinstance(arm, dict):
                continue
            cost = arm.get("cost") or {}
            train = arm.get("train") or {}
            ev = arm.get("evaluation") or {}
            acc = arm.get("mean_final_accuracy")
            if acc is None and isinstance(ev, dict) and ev:
                vals = []
                for task in ev.values():
                    if isinstance(task, dict):
                        for length in task.values():
                            if isinstance(length, dict) and "accuracy" in length:
                                vals.append(length["accuracy"])
                acc = sum(vals) / len(vals) if vals else None
            rows.append((name, _num(arm.get("inner") if isinstance(arm.get("inner"), int) else None),
                         _num(cost.get("parameters")),
                         _num(cost.get("flops_per_token")),
                         _num(train.get("steps")),
                         _num(train.get("tokens", train.get("actual_tokens"))),
                         _num(train.get("training_flops", train.get("actual_flops"))),
                         _signed(train.get("residual_flops")),
                         _num(train.get("last_batch_lanes")),
                         _num(train.get("wall_seconds")),
                         _num(acc)))
        out.extend(_table(["arm", "inner", "parameters", "FLOPs/token", "steps",
                           "tokens", "training FLOPs", "residual FLOPs", "final lanes",
                           "wall s", "mean final accuracy"], rows))
        out.append("")
        notes = screen.get("notes")
        if notes:
            out.append(str(notes))
            out.append("")
        sp = screen.get("sample_rate") or screen.get("measured_sample_rate")
        if sp:
            out.append(f"Measured screen sample rate: {_num(sp)} tokens/s.")
            out.append("")
    interventions = metrics.get("interventions") or {}
    irows = interventions.get("rows") or []
    out.extend(["### Full-checkpoint single-switch interventions", ""])
    if not irows:
        out.extend(["No full-checkpoint intervention rows were recorded.", ""])
    else:
        table = []
        for row in irows:
            table.append((row.get("switch", row.get("arm", "n/a")),
                          _num(row.get("baseline")),
                          _num(row.get("disabled")),
                          _signed(row.get("delta")),
                          _num(row.get("baseline_accuracy")),
                          _num(row.get("disabled_accuracy")),
                          _signed(row.get("accuracy_delta")),
                          _num(row.get("restored"))))
        out.extend(_table(["switch off", "held BPB baseline", "held BPB off",
                           "delta BPB", "task acc baseline", "task acc off",
                           "delta acc", "restored"], table))
        out.append("")
        restored = interventions.get("restored")
        if restored is not None:
            out.append(f"All switches restored after interventions: {_num(restored)}.")
            out.append("")


def _suite_section(metrics, out):
    suite = metrics.get("suite") or {}
    rows = suite.get("rows") if isinstance(suite, dict) else suite
    out.extend(["## Capability and persistence probes", ""])
    if not rows:
        out.extend(["No capability probe rows were recorded.", ""])
        return
    table = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        tval, cval = row.get("tron"), row.get("transformer")
        delta = None
        se = None
        if isinstance(tval, (int, float)) and isinstance(cval, (int, float)):
            delta = tval - cval
            n = row.get("n")
            if (isinstance(n, (int, float)) and n > 0 and 0 <= tval <= 1
                    and 0 <= cval <= 1):
                se = math.sqrt(max(0.0, tval * (1 - tval) / n
                                   + cval * (1 - cval) / n))
        table.append((row.get("task", "n/a"), row.get("metric", "n/a"),
                      row.get("unit", "n/a"),
                      "higher" if row.get("higher") else "lower",
                      _num(tval), _num(cval), _signed(delta),
                      _num(se) if se is not None else "n/a",
                      _num(row.get("n")), _num(row.get("seed")),
                      row.get("notes", "")))
    out.extend(_table(["task", "metric", "unit", "better", "Tron", "Transformer",
                       "margin (Tron-Transformer)", "SE(diff, binomial)",
                       "n", "seed", "notes"], table))
    out.append("")
    # Persistence/reset view: make the reset comparison explicit even though
    # its rows are also in the common capability table.
    persistence = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        haystack = " ".join(str(row.get(k, "")).lower()
                            for k in ("task", "metric", "notes"))
        if any(word in haystack for word in ("persist", "reset", "profile",
                                             "contamination", "resume", "delete",
                                             "history", "session")):
            persistence.append((row.get("task"), row.get("metric"),
                                _num(row.get("tron")), _num(row.get("transformer")),
                                _signed((row.get("tron", 0) - row.get("transformer", 0))
                                        if isinstance(row.get("tron"), (int, float))
                                        and isinstance(row.get("transformer"), (int, float))
                                        else None),
                                _num(row.get("n")), row.get("notes", "")))
    out.extend(["### Persistence and reset comparison", ""])
    if persistence:
        out.extend(_table(["task", "metric", "Tron", "Transformer", "margin",
                           "n", "notes"], persistence))
    else:
        out.append("No persistence/reset probe rows were returned by this suite. "
                   "Persistence cannot be inferred from other rows.")
    out.append("")


def _language_section(metrics, out):
    lang = metrics.get("language") or {}
    out.extend(["## Language evaluation", ""])
    if not lang:
        out.extend(["No language evaluation was recorded.", ""])
        return
    rows = []
    for view in ("web_stage", "final", "comparison_final"):
        block = lang.get(view)
        if not isinstance(block, dict):
            continue
        for arm in ("tron", "transformer"):
            stat = block.get(arm)
            if isinstance(stat, dict):
                if "bpb" in stat:
                    rows.append((view, "held web", arm, _num(stat.get("tokens")),
                                 _num(stat.get("bytes")), _num(stat.get("bpb")),
                                 _num(stat.get("ppl"))))
                if "replies" in stat or ("tokens" in stat and "bpb" in stat
                                         and view == "reply"):
                    rows.append((view, "held replies", arm, _num(stat.get("tokens")),
                                 _num(stat.get("bytes")), _num(stat.get("bpb")),
                                 _num(stat.get("ppl"))))
    reply = lang.get("reply")
    if isinstance(reply, dict):
        for arm in ("tron", "transformer"):
            stat = reply.get(arm)
            if isinstance(stat, dict):
                rows.append(("final", "held replies", arm, _num(stat.get("tokens")),
                             _num(stat.get("bytes")), _num(stat.get("bpb")),
                             _num(stat.get("ppl"))))
    out.extend(_table(["view", "held set", "arm", "tokens", "bytes", "BPB", "PPL"],
                      rows))
    out.append("")
    out.append("PPL is computed per token as exp(BPB*ln(2)*bytes/tokens); "
               "the held byte and token counts are recorded above.")
    out.append("")
    comparison = lang.get("comparison_final") or {}
    if comparison:
        out.append(f"Exact historical stage mix: web {_num(comparison.get('web_tokens'))} tokens; "
                   f"chat {_num(comparison.get('chat_tokens'))} tokens. "
                   f"Continuation outside the primary ledger: {_num(comparison.get('continuation_tokens'))} "
                   f"tokens, {_num(comparison.get('continuation_flops'))} FLOPs.")
        out.append("")
    ref = lang.get("historical_reference")
    if ref:
        out.append("Historical reference metrics (from the old control run): "
                   + ", ".join(f"{k}={_num(v)}" for k, v in ref.items()
                               if not isinstance(v, (dict, list)))
                   + ".")
        out.append("")
    recall = lang.get("recall")
    if isinstance(recall, dict) and recall:
        rrows = []
        gaps = sorted({g for arm in recall.values() if isinstance(arm, dict)
                       for g in arm}, key=lambda x: str(x))
        for gap in gaps:
            row = [str(gap)]
            for arm in ("tron", "transformer"):
                stat = (recall.get(arm) or {}).get(gap) or (recall.get(arm) or {}).get(str(gap))
                if isinstance(stat, dict):
                    row.append(f"{_num(stat.get('accuracy'))} "
                               f"({_num(stat.get('correct'))}/{_num(stat.get('total'))})")
                else:
                    row.append("n/a")
            rrows.append(tuple(row))
        out.extend(_table(["gap tokens", "Tron exact recall", "Transformer exact recall"],
                          rrows))
        out.append("")


def _samples_section(metrics, out):
    samples = metrics.get("samples") or {}
    rows = samples.get("rows") if isinstance(samples, dict) else None
    out.extend(["## Paired unfiltered sample pairs", ""])
    if not rows:
        out.extend(["No sample pairs were recorded.", ""])
        return
    out.append("Same prompts, unfiltered generations (no post-hoc selection):")
    out.append("")
    table = []
    for row in rows:
        table.append((_num(row.get("dialog")), _num(row.get("turn")),
                      str(row.get("user", "")),
                      str(row.get("tron", "")),
                      str(row.get("transformer", ""))))
    out.extend(_table(["dialog", "turn", "User", "Tron", "Transformer"], table))
    if isinstance(samples, dict) and samples.get("path"):
        out.append("")
        out.append(f"Full pairs are also stored at `{samples.get('path')}`.")
    out.append("")


def _observations_section(metrics, out):
    out.extend(["## Uncertainties and plain-English observations", ""])
    uncertainties = metrics.get("uncertainties")
    out.extend(["### Uncertainties", ""])
    if isinstance(uncertainties, list) and uncertainties:
        for item in uncertainties:
            out.append(f"- {item}")
    else:
        out.append("- Point estimates are reported with their n and seed as recorded; "
                   "binomial standard errors are shown for fraction-valued paired rows "
                   "in the capability table where both arms lie in [0, 1].")
        out.append("- The synthetic screen and suite are finite paired probes, not a "
                   "population survey; multiple endpoints and one training seed limit "
                   "statistical claims. Paired sample generations are unfiltered and "
                   "illustrative, not a benchmark.")
    out.append("")

    # Compute descriptive counts from the suite.
    suite = metrics.get("suite") or {}
    rows = suite.get("rows") if isinstance(suite, dict) else suite
    wins = failures = 0
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        tval, cval = row.get("tron"), row.get("transformer")
        if not isinstance(tval, (int, float)) or not isinstance(cval, (int, float)):
            continue
        if tval == cval:
            continue
        tron_better = (tval > cval) if row.get("higher") else (tval < cval)
        if tron_better:
            wins += 1
        else:
            failures += 1
    lang = metrics.get("language") or {}
    out.extend(["### Plain-English observations", ""])
    if metrics.get("toy"):
        out.extend([
            "- **Toy smoke fixture:** this run used tiny dimensions, few batches and a "
            "local tiny control. It verifies plumbing and artifacts only. No statement "
            "below is a claim about Tron v3 versus the trained transformer.",
        ])
    out.append(f"- On the recorded capability rows, Tron scored better on {wins} "
               f"endpoints and the transformer scored better on {failures}; ties or "
               "unavailable comparisons are omitted.")
    final = lang.get("final") if isinstance(lang, dict) else None
    if isinstance(final, dict):
        tb, cb = _get(final, "tron", "bpb"), _get(final, "transformer", "bpb")
        if isinstance(tb, (int, float)) and isinstance(cb, (int, float)):
            winner = "Tron" if tb < cb else ("transformer" if cb < tb else "neither")
            out.append(f"- Held web language BPB at the final checkpoints: Tron "
                       f"{_num(tb)} vs transformer {_num(cb)} (lower is better; "
                       f"observed winner: {winner}).")
    reply = lang.get("reply") if isinstance(lang, dict) else None
    if isinstance(reply, dict):
        tb, cb = _get(reply, "tron", "bpb"), _get(reply, "transformer", "bpb")
        if isinstance(tb, (int, float)) and isinstance(cb, (int, float)):
            winner = "Tron" if tb < cb else ("transformer" if cb < tb else "neither")
            out.append(f"- Held reply BPB: Tron {_num(tb)} vs transformer {_num(cb)} "
                       f"(observed winner: {winner}).")
    out.extend([
        "- Limits: these are paired finite probes from this run only. Inference "
        "cost, wall time and correctness on other data or longer streams are not "
        "established by these numbers, and the transformer control is a single "
        "pretrained checkpoint at the matched estimate.",
        "- The equal-compute accounting excludes scan, elementwise, reduction and "
        "optimizer work; it is a matrix-FLOP estimate, not measured hardware energy.",
    ])
    if metrics.get("toy"):
        out.append("- **No toy claims:** do not quote any toy number as evidence for "
                   "or against the architecture.")
    out.append("")


def render(metrics: dict) -> str:
    """Return a Markdown report for the supplied metrics mapping."""
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dict")
    out = []
    toy = bool(metrics.get("toy"))
    title = "# Tron v3 — Round 13 equal-compute results"
    if toy:
        title += " (TOY SMOKE ONLY)"
    out.extend([title, ""])
    if toy:
        out.extend([
            "> **TOY SMOKE RUN.** This run uses tiny dimensions, two local batches per "
            "stage and a tiny locally trained control. It checks the driver, artifacts "
            "and reporting path offline on CPU. It is **not** an architecture result, "
            "makes **no toy claims**, and its FLOP ledger constraints are not enforced.",
            "",
        ])
    else:
        out.extend([
            "This report compares a fresh all-on Tron v3 run against the historical "
            "R11 equal-FLOP transformer control. Signed residuals are kept; no exact "
            "unrounded equality is asserted when a residual is nonzero.",
            "",
        ])
    _ledger_section(metrics, out)
    _tokens_section(metrics, out)
    _screen_section(metrics, out)
    _suite_section(metrics, out)
    _language_section(metrics, out)
    _samples_section(metrics, out)
    _observations_section(metrics, out)
    artifacts = metrics.get("artifacts") or {}
    checkpoints = metrics.get("checkpoints") or {}
    out.extend(["## Artifacts and completion", ""])
    if checkpoints:
        for key, value in checkpoints.items():
            if isinstance(value, dict):
                value = value.get("path", value)
            if isinstance(value, (str, int, float, bool)) or value is None:
                out.append(f"- checkpoint `{key}`: `{value}`")
    if artifacts:
        for key, value in artifacts.items():
            if isinstance(value, str):
                out.append(f"- `{key}`: `{value}`")
    out.append(f"- complete: {_num(metrics.get('complete'))}")
    out.append("")
    return "\n".join(out)
