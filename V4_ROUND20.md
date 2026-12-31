# Round 20 — partial implementation, production blocked

Built an incremental windowed transformer and experimental hybrid side path, the differentiable two-hop graph, atomic profile storage, data/ledger/statistics primitives and a basic atomic training checkpoint. Production execution is intentionally blocked: this is not the full Round 20 plan. In particular the synthetic episode generator, production data acquisition and manifests, full trainer/scheduler and resume, frozen evaluations, cumulative watchdog, complete branch telemetry and report generation remain to be built and validated. The matrix ledger compares the specified formulas; it does not independently instrument every executed matrix call. No Stage A or B results exist.

CPU smoke, four updates per arm, d=s=64, L=2, inner=128, T=256, batch 2, byte codec, one CPU thread and bf16 autocast:

| Arm | Parameters | First CE (nats/token) | Fourth CE | Seconds |
|---|---:|---:|---:|---:|
| P | 103,872 | 5.55705 | 5.46860 | 0.40 |
| H | 286,141 | 5.55787 | 5.46334 | 0.83 |
| T3 | 180,912 | 5.57315 | 5.20347 | 0.93 |

These are toy training losses, not benchmark results. Run via `OMP_NUM_THREADS=1 .venv/bin/python -m bench3.round20 --smoke`. The intended commands in the plan (`bash runs/slate-v4/l4_round20.sh --resume` and `bash runs/slate-v4/l4_round20.sh --resume --stage-b`) currently exit with an INCOMPLETE error and must not be used as production runs. The latter would also require separate Stage B authorization and a valid A pass.
