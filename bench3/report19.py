"""Render only durable results. Partial reports cannot unlock scaling."""
from pathlib import Path
from .proof19 import MODES


def report(out, cfg, cells, done=False):
    required = {(s, f) for s in (19, 119, 219) for f in (1, 4, 16)}
    complete = (done and not cfg["smoke"] and len(cells) == 9
                and {(c["seed"], c["f"]) for c in cells} == required
                and cfg["steps"] == 2000 and cfg["draws"] == 10000
                and all(c["n"] == 512 and c["dev"]["n"] == 256 for c in cells))
    verdict = ("BLOCKED — incomplete or smoke" if not complete else
               "KILL" if any(c["failures"] for c in cells) else "PASS — text trial only")
    lines = [f"# {verdict}", "", "## Round 19 · Stage 0", "",
             "Point estimates govern every seed and fan-out separately. Brackets show paired "
             "95% whole-episode bootstrap intervals. Accuracy and drops use fractions.", "",
             "|Model|Parameters|Matrix FLOPs/example|Updates/seed|Batch|",
             "|---|---:|---:|---:|---:|"]
    for name, size in cfg["sizes"].items():
        lines.append(f"|{name}|{size['parameters']}|{size['train_matrix_flops_per_example']}|"
                     f"{cfg['steps']}|128|")
    lines.extend(["", "One-hop dev accuracy, both probes pooled", "",
                  "|Seed|Examples|Tron|Transformer controller|Plain transformer|", "|---|---|---|---|---|"])
    def fmt(c, k):
        lo, hi = c["ci95"][k]
        return f"{c['mean'][k]:.4f} [{lo:.4f}, {hi:.4f}]"

    for seed in cfg["seeds"]:
        dev = next((c["dev"] for c in cells if c["seed"] == seed), None)
        if dev:
            lines.append(f"|{seed}|{dev['n']}|"+
                         "|".join(fmt(dev,k) for k in ("tron","transformer","plain"))+"|")

    def table(title, keys):
        lines.extend(["", title, "", "|Seed|F|N|"+"|".join(keys)+"|Misses|",
                      "|---"*(4+len(keys))+"|"])
        for c in cells:
            lines.append(f"|{c['seed']}|{c['f']}|{c['n']}|"+"|".join(fmt(c,k) for k in keys)
                         +"|"+(", ".join(c["failures"]) or "none")+"|")

    table("Joint ≥.95, preserved ≥.98, detached ≥.90, stale ≤.05, one row =1",
          ["joint", "preserved", "detached", "stale", "one_row"])
    table("Post-redirect causal drops ≥.50 each and recovery of prior predictions",
          ["restore_drop", "snapshot_drop", "live_drop", "reverted"])
    table("Joint live successes per redirect write through redirect and through noise, "
          "and paired Tron minus transformer joint accuracy",
          ["gain", "gain_noise", "transformer_joint", "joint_delta"])
    table("Direct plain transformer with unrestricted history and paired Tron minus plain joint accuracy",
          ["plain_joint", "plain_preserved", "plain_detached", "plain_delta"])
    lines += ["", "Full-history input bytes at final probe, excluding queries", "",
              "|Seed|F|Bytes|", "|---|---|---|"]
    for c in cells:
        lines.append(f"|{c['seed']}|{c['f']}|{c['plain_history_bytes']}|")
    lines += ["", "## Replays", "", "Pointer and eager answers checked individually for equality. "
              "A pointer tie establishes execution equivalence. Timings cover executor calls only.",
              "", "|Seed|F|Mode|All probes|Live after|Copies throughout|Detached joint|",
              "|---|---|---|---|---|---|---|"]
    for c in cells:
        for mode in MODES:
            prefix = "" if mode == "tron" else mode+"_"
            lines.append(f"|{c['seed']}|{c['f']}|{mode}|"+
                         "|".join(fmt(c,prefix+k) for k in
                                  ("accuracy","after","preserved","detached"))+"|")
    lines += ["", "## State costs", "", "Episode means except pooled p95 in microseconds. "
              "Diff counts changed rows at redirect. Eager includes index and cache writes.",
              "", "|Seed|F|Mode|Payload B|Allocated B|Writes|Changed|Redirect|Diff|Add|Remove|Reads|Update p95|Query p95|",
              "|---"*14+"|"]
    for c in cells:
        for mode in MODES:
            lines.append(f"|{c['seed']}|{c['f']}|{mode}|"+
                         "|".join(fmt(c, mode+"_"+k) for k in
                                  ("bytes","allocated","writes","changed","redirect","diff","add","remove","reads"))
                         +"|"+"|".join(f"{v:.3f}" for v in c["p95_us"][mode])+"|")
    lines += ["", "## Failure localization", "",
              "|Seed|F|Replay|Joint|Preserved|Detached|Misses|", "|---"*7+"|"]
    for c in cells:
        for label, r in c["diagnostics"].items():
            lines.append(f"|{c['seed']}|{c['f']}|{label}|"+
                         "|".join(fmt(r,k) for k in ("joint","preserved","detached"))
                         +"|"+(", ".join(r["failures"]) or "none")+"|")
    tmp = Path(out)/"report.tmp"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(Path(out)/"REPORT_R19.md")
    return verdict
