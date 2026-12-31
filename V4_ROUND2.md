# Slate v4 round 2 — what survives a stronger control?

**Keep the default unchanged.** A small learned ID filter is promising for
repetition. It also helps the controls. On a task that changes the alphabet
of the answer, the banded transformer beats every Slate arm tested there.
There is no trained 45M result, speed win, geometry claim or basis for scaling.

## Audit of round 1

* Re-ran `./smoke_test.sh --v4 --tiny --rates .006 --arms default ce fixed
  --out runs/slate-v4/r2-reproduction` before changing the code. Seed 17
  reproduced transformer 2.1760, Mamba-style 1.5054, adaptive 1.7931,
  CE 1.7851 and fixed 1.7494. The test really was just 280 labels / 320 bytes.
  The previously reported L4 3.91 vs 3.45 vs 3.87 numbers were **v3 train**
  BPB, not held-out scores or measurements of v4.
* `unpack` supplies a BOS then shifted inputs per document. Target scores
  use the learned readout and any copy mixture, not the routing loss.
  `measureHeld` sums negative log probabilities and bytes, not pack ratios.
  The auxiliary hook bounds interference at the score tensor only. The
  test against explicit differentiation passed; this does not imply that
  the Adam update improves BPB. Fixed and adaptive both trailed CE in
  the new five-seed grammar check.
* The original tiny transformer has one head and a 32-ID window. The
  mask limited information but the ledger charged full-square products.
  `local` (four heads, window 8) helped; physically restricting the products
  (`band`) bought 167 rather than 130 grammar updates and changed the
  comparison to Slate CE from 1.646 vs 1.560 to **1.457 vs 1.560**.
  This is an implementation and budget effect, not new model capacity.
* The previous GPU preflight tested dual clocks end-to-end, which bypass
  the fast clock kernel. It tested clock coefficients separately but did
  not reject silent scan/clock fallback. The new preflight checks dispatch,
  delay adjoints, single-clock models, band gradients and target/full scores.
  CPU fallback does **not** test Triton or BF16.

## Paired CPU study

PyTorch 2.6.0+cpu, FP32, one thread per process. Each column is a separate
generated corpus. ByteRent fits only on training documents. Grammar is the
original ten-clause task. Echo repeats two random letters after 1–8 random
distractors and delimiters. Shift uses the grammar draws but maps both
answer letters into disjoint alphabets (+13); delimiters can still repeat.
Tokenization, packing and digest splits can change, so compare models
**within** columns. Test sizes: 32 packs each, 2,560 / 2,920 / 2,960 bytes.

Mean held-out BPB; lower is better. Parentheses give the seed-17 dev-selected
peak LR in thousandths. Test seeds 101, 131, 151, 181 and 211 share one
data order per fixture. No tuning on those seeds. These are exploratory
results on reused synthetic tasks, not a locked qualification set.

| Arm | Grammar | Echo | Shift |
|---|---:|---:|---:|
| Transformer original | 2.139 (24) | 2.825 (12) | 1.767 (24) |
| Full pack | 2.141 (12) | 2.902 (12) | 1.934 (24) |
| Local, dense mask | 1.646 (12) | 2.411 (24) | 1.370 (24) |
| Local, banded | 1.457 (12) | 2.373 (12) | 1.313 (12) |
| Banded + imprint | 1.410 (24) | 1.924 (24) | 1.325 (24) |
| Mamba-style | 1.308 (24) | 2.342 (12) | 1.263 (24) |
| Mamba-style + imprint | 1.325 (24) | 1.894 (24) | 1.221 (24) |
| Slate CE | 1.560 (12) | 2.342 (12) | 1.413 (24) |
| Slate imprint | 1.348 (24) | 1.912 (12) | 1.485 (12) |
| Slate phase | 1.528 (24) | 2.348 (12) | 1.365 (24) |
| Slate phase + imprint | 1.359 (48) | 1.895 (24) | 1.370 (24) |
| Slate phase, self only | 1.530 (12) | 2.347 (12) | 1.444 (12) |

Relative BPB reduction of `phaseImprint` vs `bandImprint` across paired
seeds, mean ± sample SD: grammar +3.53 ± 3.22% (5/5 positive), echo
+1.49 ± 0.67% (5/5), shift **−3.40 ± 4.16%** (1/5). Not confidence
intervals. The dense local + imprint means were 1.399 / 1.959 / 1.369;
its grammar dev BPB was 1.411 vs 1.370 for the banded version. Mamba-style
remains a critical control. A gain on repeats alone is not evidence of
general reasoning or recall.

Each trial spends 98–100% of a common 1.4113 estimated GFLOP ceiling,
using the longest whole-pack prefix. For example on grammar `phaseImprint`
used 168 updates, 12,391 IDs, 1.4068 GFLOPs; `bandImprint` used 166,
12,251, 1.4096. Tiny grid 17,104–17,425 parameters. The arithmetic is
**not** trace calibrated. It excludes integer work, optimizer and memory
traffic. Hyperparameter search and evaluation are separate from each
trial's budget. We did not tune depth, warmup or clipping.

Reproduce the main table (each row printed as JSON with per-seed BPB;
scratch checkpoints are discarded). Some sweeps used the first five LRs
then added .096 dev-only to check the outer boundary. That did not change
the main selections. Omitting `--seeds` runs dev only.

```bash
for fixture in grammar echo shift; do
  .venv/bin/python -m slate.study --fixture "$fixture" \
    --arms transformer full local band localImprint bandImprint mamba mambaImprint ce imprint phase phaseImprint phaseSelf \
    --rates .003 .006 .012 .024 .048 .096 --seeds 101 131 151 181 211
done
```

### What didn't transfer

Same seeds and budget; additional screens used `.003 .006 .012 .024 .048`.
These compare individually LR-selected recipes, not identical optimization
trajectories. Tiny numbers should not select a production configuration.

| Slate ablation | Grammar | Echo |
|---|---:|---:|
| Round 1 fixed / adaptive | 1.573 / 1.578 | — |
| Delay / relay | 1.670 / 1.575 | 2.347 / 2.346 |
| Relay self only / without tape | 1.557 / 1.576 | 2.347 / 2.347 |
| Recent / delayRecent / relayRecent | 1.590 / 1.571 / 1.532 | 2.362 / 2.346 / 2.345 |
| Uniform / rhythm | 1.712 / 1.699 | 2.366 / 2.253 |
| Imprint self only / without tape | 1.352 / 1.360 | 1.913 / 1.904 |
| Imprint with input delay | 1.354 | 1.895 |

The raw delay looked better on grammar dev than CE (1.585 vs 1.728)
but regressed across seeds. Shortlist supervision did not consistently
help. Removing lateral edges from imprint changed grammar BPB by <1%;
even the stronger phase vs phaseSelf result on shift did not replicate
on the other fixtures. No consistent evidence for the geometry yet.

## Equal training data and CPU speed

One sequential study process, 64 updates, 4,775 IDs / 6,240 bytes, same
five seeds, common .012 LR, no tuning. Mean held-out grammar BPB and
median training IDs/s including optimizer, excluding checkpoint I/O and
evaluation. Short host-dependent timings, **not matched FLOPs or time**.

| Arm | BPB | IDs/s |
|---|---:|---:|
| Transformer original | 2.703 | 29,432 |
| Banded / banded + imprint | 2.323 / 1.991 | 26,003 / 21,036 |
| Mamba-style / with imprint | 1.986 / 1.745 | 18,300 / 15,519 |
| Slate v3 | 2.579 | 4,017 |
| Slate CE / imprint | 2.124 / 1.758 | 8,880 / 8,290 |
| Slate phase / phase + imprint | 2.117 / 1.841 | 8,529 / 7,972 |

```bash
.venv/bin/python -m slate.study --updates 64 --rates .012 --seeds 101 131 151 181 211 \
  --arms transformer band bandImprint mamba mambaImprint ce imprint phase phaseImprint v3
```

## Mechanisms and cost

* **Delay** replaces the rank-factorized lag with
  `h[t] = sum_i a[i] * u[t-i]` per channel for `i=1..10`. Drive sees
  `u+h`; **relay** also adds `h/sqrt(D)` to the residual update before
  depth scaling. **Phase** instead projects the current input alone, then
  applies `z += h` with raw projected `z` as the delay source. Read gate
  and clock see only current-plane input. Start channels at lags 1–4 in
  rotation; learn every tap. Tiny uses H=20 instead of 16 for these arms,
  16 phase taps; proxy retains H=2048 with four phase taps. A projection
  location comparison is thus not a single-factor ablation.
* Charge `2KC` forward per ID for K taps on C lanes, replacing `4D·rank`,
  plus relay scale/add or the changed addition width. Persist only `KC`
  detached FP32 values per plane instead of D. Packed taps require
  `age <= position`. The Triton reverse tile owns each source and gathers
  reachable destination gradients; partial weight sums reduce over tiles.
  No inverse decay, dense token pairs or atomic write conflicts.
* **Recent** adds `0.3 * mean(1[y in S] * -log softmax(logits[S])[y])`
  to CE. S contains unique input IDs through t in the last 12 positions
  of this tile and document. This scores the neural branch, not the
  mixture. Membership depends on the label only in the loss. Charge
  `24·12+2V` extra training FLOPs/ID for the shortlist and gradient merge.
* **Imprint** is a 16-step convolution over categorical input impulses.
  Write scalar `s[t]` once from the first 16 normalized features. At t,
  ID `x[t-j]` contributes `exp(s[t-j]+profile[j])` to its bin. Normalize
  across valid writes, summing duplicates. A separate sigmoid mixes this
  histogram with the existing prediction, initially at logit −3. No query
  compares against past keys; only the global filter varies with age.
  Exclude BOS, padding and prior documents; empty histories use the original
  distribution. `uniform` fixes both terms to zero, `rhythm` learns only
  the profile. Target-only gathers matching mass; full decoding scatters.
  Carry 15 IDs and detached write strengths (180 bytes); +49 parameters
  for the full filter. Charge 248 forward FLOPs/ID including both scalar
  projections, padded slots and mixing. This is distinct from the literal
  tape, retained unless explicitly disabled.
* **Band** is a transformer control only. For window W and query block B,
  each block sees `W+B−1` keys with a causal, document-local mask. Charge
  `ceil(T/B) B (W+B−1)` pairs instead of `T²`, including padding. Tiny
  `(W,B)=(8,1)`, proxy `(128,32)`. `full` covers the full 128/2,048 pack.
  None of the attention paths are used by Slate.

## Limits and next check

The two `.venv` discovery suites passed 62 CPU tests (7 prototype, 55
main); four CUDA-only cases skipped. The CPU preflight exercised 42
kernel cases via fallbacks. All 48 arms ran three updates on identical
generated packs (286 scored IDs each). Tiny relay and
imprint streamed 262,144 IDs in 512-ID tiles with fixed state storage;
this is not a retrieval score. In-memory CPU proxy checks (seed 241,
96 random IDs in two documents, 41+55) passed full vs target-only and
finite CE backward on band, Mamba-style, Slate CE and phase with and
without imprint. Phase + imprint: 46,511,218 parameters, initial NLL
9.8292 nats/ID vs ln(16,384) ≈ 9.7041. Not a training comparison.

Next: [approved L4 commands](README_SMOKE.md). Require BF16/Triton
parity, cost calibration, held-out natural text, comparable tuning and
negative controls before choosing a recipe. Keep [the gates](SLATE_GATES.md)
unchanged. No GPU timing or completion estimate follows from this study.
