# Round 15 · What survives an intervening stream?

A symbol can acquire a meaning after the optimizer stops. The useful question is whether a later observation can **replace just that meaning** while activity continues elsewhere. Persistent rows give a very specific prediction. A stream can perturb the other rows indefinitely without changing the one under test. A recurrent vector can learn to do this too. A bounded input window loses evidence entirely, while a full-history transformer must identify the applicable observation among competing records. Full attention could solve all three tasks.

## Protocol

Each seed generates fresh independent lanes. Each event has eight one-hot sensor lines, eight symbol or action lines and one scalar feedback channel. Four randomly chosen sensors receive the evidence below. Four others carry unrelated observations. A shuffled set of four queries exposes only the sensor lines. The objective is cross entropy on those four decisions. At evaluation, weights stay fixed and every lane starts empty. The primary measure is decision accuracy.

| Probe | Evidence and target | Prediction |
|---|---|---|
| Binding | One random symbol per sensor out of eight | A sum should suffice. Full attention should be competitive if it learns matching. |
| Correction | Two presentations of the same stale symbol and one different replacement | Summing reinforces the stale association. Attention must distinguish recency even at unseen distances. |
| Reversal | Two logged trials under the old binary preference and one under the current preference. Each sensor independently flips with probability one half. Uniform actions earn +1 for a match and −1 otherwise. Select the currently preferred action. | Learning the interaction of action and outcome should matter. Muting feedback should reduce accuracy to half. |

Training uses 32 events with either zero or 16 interfering observations after the evidence block. Evaluation uses zero or 128, followed by four queries. At the long delay the short window has no direct evidence. Each full run evaluates 512 independent lanes per seed per gap. The reversal task measures decisions from deterministic logged feedback. It cannot establish exploration, delayed credit assignment or robustness to noisy rewards. Score switched and stable sensors separately. Always inverting a remembered old preference fails the stable control. The synthetic sensor vocabulary is fixed, and no test requires allocating an unseen address.

## Mechanism and comparisons

`tron3/event15.py` isolates the recurrent registers and corrective rows from the Round 13–14 design using the existing affine scan. Each explicit sensor line directly addresses a row. This gives Tron a structural advantage in routing. There is no learned language front end here. The event encoder learns the drive, register clock, value and **32 independent write rates per event**, extending the earlier scalar gate. An addressed coordinate moves a learned fraction of the distance to its proposed value. Other rows have unit retention. Reads use the prior bank. In streaming inference the carry is 32 register and 256 bank floats, 1,152 bytes per lane regardless of stream length. Parallel training and evaluation allocate transient histories. No history attention runs inside Tron.

Disable bank writes to isolate the register path. Remove the subtraction of the prior value to test additive writes, then train an independent additive specialist to check compensation. Mute rewards at evaluation for a feedback control. These interventions cannot isolate the benefit of individual gate coordinates or establish that the whole language model uses this mechanism. No claim about sleep, routing or episodic storage follows.

`bench3/events15.py` supplies the same events to all arms. The plain causal transformer observes the last 12 support events and four queries as one decision block. The second transformer receives every event available to Tron, including the complete long history. Both use a single pre-norm four-head block with sinusoidal positions relative to the end. The GRU sees the whole stream. Only complete records enter training. The 16-event observation policy is part of the control, independent of compute budgeting.

| Arm | Parameters | Matrix FLOPs per training record | L4 updates |
|---|---:|---:|---:|
| Tron and retrained additive | 12,692 | 2,345,472 | 500 |
| Transformer 16 | 12,704 | 1,248,256 | 939 |
| Transformer full | 12,704 | 2,594,816 | 452 |
| GRU | 12,712 | 2,257,920 | 519 |

All arms use AdamW at 0.004 with gradient clipping at 1, batch 64. Following the R13 matrix ledger, count six FLOPs per trainable matrix MAC, subtract two for missing sensor input gradients and include triangular QK and AV products. This estimates algorithmic matrix work. It excludes pointwise operations, scans, reductions, optimizer and kernel padding. It does not match energy or wall time. Round to the nearest complete batch and record the residual. Different record counts are deliberate. Parameter and full training budget deviations are under 0.2%.

Scores and paired differences use seeds 15, 115 and 215 with two-sided 95% Student intervals (two degrees of freedom). Intervals can extend beyond the feasible range. A positive verdict requires positive lower paired bounds against all three controls and bank removal. Overwrite attribution additionally requires both additive comparisons. Treat these as exploratory with three seeds and multiple comparisons. A tie with full attention would still support a fixed-state implementation of the same capability.

## Running locally and on L4

From the checkout root with the existing PyTorch environment, no data or weight downloads are needed.

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s tests -p test_round15.py -v
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m bench3.round15 --smoke --out "$(mktemp -d)/smoke"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m bench3.round15 --pilot --out "$(mktemp -d)/pilot"
bash runs/slate-v4/l4_round15.sh
# After a reclaim on the same persistent disk
bash runs/slate-v4/l4_round15.sh --resume
```

The L4 launcher uses /data/slate-work/.venv/bin/python and writes under /data/slate-work/runs/slate-v4/tron-r15. A fresh run refuses existing output. A timeout sends TERM after 14,340 seconds with 30 seconds of grace per invocation. Runtime on L4 is unverified. The 45 small jobs checkpoint every 25 updates or 20 minutes, at evaluation and on catchable failure. An interrupted optimizer update or hard kill falls back to the last atomic checkpoint. Each training step seeds its own generator, with a disjoint held-out range. Resume with the same code and device type. Numbered JSONL files hold training metrics and evaluation counts, numbered PT files hold final weights, and latest.pt tracks progress. Completion builds metrics.jsonl, summary.jsonl and CAPABILITIES_R15.md.

## CPU pilot results

The pilot uses batch eight, 180 Tron updates and matched matrix budgets, with 64 held-out lanes per seed per gap. These are exploratory measurements on small specialists. During development a history test caught an incorrectly placed delay. All results below use the corrected generator. An earlier always-flip variant let a retrained sum reach 100% on reversal. The mixed protocol below removes that shortcut.

The strongest evidence is for replacing stale information. At gap 128, removing subtraction from the trained update destroys correction and reversal while leaving binding and stable preferences intact. Retraining the sum recovers little on changes. Muting rewards brings reversal close to chance. Full attention nearly matches one-shot recall, so there is no clear accuracy advantage there. The full transformer also extrapolates beyond its training positions at gap 128. These comparisons do not establish a general attention limitation.

Decision accuracy in %, mean [95% t interval] across three seeds. Δ in points against the highest mean control. Paired intervals are exploratory, without selection or multiple comparison adjustment. Gap counts interfering events.

| Capability / gap | Tron | Transformer 16 | Transformer full | GRU | Δ | CI | Verdict | Mechanism |
|---|---|---|---|---|---|---|---|---|
| binding / 0 | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 33.9 [18.4, 49.3] | +0.0 vs window | [0.0, 0.0] | inconclusive | bank |
| binding / 128 | 100.0 [100.0, 100.0] | 14.6 [10.2, 19.0] | 93.1 [80.2, 106.0] | 9.6 [6.5, 12.8] | +6.9 vs full | [-6.0, 19.8] | inconclusive | bank |
| correction / 0 | 100.0 [100.0, 100.0] | 99.9 [99.3, 100.4] | 66.0 [36.5, 95.6] | 30.3 [23.3, 37.4] | +0.1 vs window | [-0.4, 0.7] | inconclusive | overwrite |
| correction / 128 | 100.0 [100.0, 100.0] | 13.2 [9.7, 16.6] | 6.2 [0.8, 11.7] | 10.7 [8.2, 13.1] | +86.8 vs window | [83.4, 90.3] | edge | overwrite |
| reversal / 0 | 100.0 [100.0, 100.0] | 78.7 [29.2, 128.2] | 46.0 [31.7, 60.3] | 48.9 [37.5, 60.4] | +21.3 vs window | [-28.2, 70.8] | inconclusive | overwrite |
| reversal / 128 | 100.0 [100.0, 100.0] | 48.5 [47.3, 49.8] | 45.7 [22.3, 69.1] | 49.7 [47.5, 52.0] | +50.3 vs gru | [48.0, 52.5] | edge | overwrite |
| stable / 0 | 100.0 [100.0, 100.0] | 87.6 [54.8, 120.4] | 68.9 [32.2, 105.6] | 48.0 [38.1, 57.9] | +12.4 vs window | [-20.4, 45.2] | inconclusive | bank |
| stable / 128 | 100.0 [100.0, 100.0] | 54.2 [49.5, 58.9] | 54.1 [16.4, 91.9] | 45.7 [26.2, 65.1] | +45.8 vs window | [41.1, 50.5] | edge | bank |

## Interventions and retraining

| Capability / gap | Bank off | Switch to sum | Train sum | Reward muted |
|---|---|---|---|---|
| binding / 0 | 15.9 [9.0, 22.8] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | — |
| binding / 128 | 12.5 [12.5, 12.5] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | — |
| correction / 0 | 16.4 [9.1, 23.7] | 0.0 [0.0, 0.0] | 3.9 [-1.5, 9.3] | — |
| correction / 128 | 12.4 [11.2, 13.5] | 0.0 [0.0, 0.0] | 3.0 [-2.9, 8.8] | — |
| reversal / 0 | 51.3 [38.7, 64.0] | 0.0 [0.0, 0.0] | 18.0 [-20.8, 56.8] | 52.2 [36.0, 68.4] |
| reversal / 128 | 50.3 [48.0, 52.5] | 0.0 [0.0, 0.0] | 15.2 [-8.6, 39.0] | 49.7 [46.7, 52.8] |
| stable / 0 | 53.5 [49.8, 57.1] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 52.0 [40.6, 63.5] |
| stable / 128 | 54.3 [34.9, 73.8] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 54.9 [35.2, 74.6] |
