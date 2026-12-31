# Round 7 — separating prediction, copying and routed state

**Decision:** keep `fixed` as the FineWeb lead to audit and `register`
as the synthetic reference. Test the routed factorial on L4; do not
promote it on arithmetic alone. Retire `rootLock` (historical regression
coverage only). No new GPU result, corpus access or speedup claim here.

## 1. Review: does 1.9488 identify a field advantage?

No. The supplied R5 seed-101 screen on FineWeb-Edu gives 1.9488 −
2.5699 = **−0.6211 BPB** vs Transformer and −0.5674 vs bandImprint
at 6M IDs. Equal IDs, not equal compute or time: 1684.4 vs 2406.7 TF,
219.9 vs 174.8 training seconds. At Transformer's 2M quality, the
observed 500K fixed endpoint gives 5.73× arithmetic and 3.23× wall.
At its 6M quality, 2.5840 **misses** 2.5699 by .0141; the first observed
hit is 2M (4.29×, 2.38×), not a joint 3×. No interpolation. These
are supplied rounded endpoints, not independently reproduced L4 logs.

The CPU “inversion” is partly a change of comparator. Fixed lost to
register on tiny grammar, not necessarily to Transformer. Two 16-lane
planes with four buckets, 320 IDs and short synthetic dependencies
are not nine 2,048-lane planes with 32 buckets and 16,384 IDs.
Shift changes the answer alphabet; longRemap requires retaining an
arbitrary permutation cue across 24–48 distractors, with raw bytes
and no answer merges. Natural language can reward frequent short
transitions and verbatim spans without solving that problem. Token-ID
modulo prediction may regularize early features, but is not semantic
supervision. R6's private-write/clock intervention changed both
content and scale; its initial trace norms do not identify a trained
cause either. No existing endpoint separates these hypotheses.

### Audit of the scoring and training path

- `multiplier.py` and `screen.py`: one pinned sample-10BT stream, exact
  raw-document SHA-256 deduplication and split, train-only ByteRent fit,
  whole documents fitting 2,048 IDs, identical prefix and held packs
  within each budget. Long records are excluded, near duplicates are
  not removed, and 32 test packs are a small reused sample. Tuning
  sees dev only. Every horizon is a new cosine fit, not a checkpoint
  on a shared curve. The manifest now distinguishes the new protocol.
- `planar.py` and `objective.py`: previous-input lag resets at BOS,
  spatial firing is token-local, the previous trace is masked at reset.
  Target labels enter the likelihood and **training** objective only.
  Ahead masks `reset[1:]`, including the last prediction before each
  boundary. The score hook adds the weighted local gradient once with
  the same microbatch scale as CE. Evaluation under inference mode
  sums target log probabilities in FP64 and divides by original bytes
  and ln(2), never by IDs or by an auxiliary-augmented loss.
- `controls.py`: Transformer is pre-norm RoPE/SwiGLU with a **1,024**
  ID cap, not unrestricted attention. `full` tests 2,048; `bandImprint`
  has a 128-ID band and a learned recent-token mixture. Masks respect
  document and causal order. Learned RMSNorm vs Slate's parameter-free
  RMS and different residual scaling remain architecture differences.
  Matching parameters does not equalize optimization. The packed dense
  attention ledger charges all pairs even when masked, not measured
  device instructions. Compare against the banded control too.
- `train.py`: same AdamW betas (.9, .95), clipping at 1, 3% warmup,
  cosine to 10%, BF16 GPU autocast, target-only training, one pack per
  update, hence no replay. Global clipping sees auxiliary gradients
  too. `totalSeconds` includes synchronized updates and diagnostics,
  not data preparation, checkpoint I/O, evaluation or LR search.
  `scoreTargets` also computes a winner for tape models; this and
  tape lookups are real time costs, not fully modeled FLOPs. No
  arm-specific label leak or BPB denominator mismatch found by this
  audit. The supplied CUDA causality and gather checks are prior
  evidence, not a replacement for the new preflight.

### 1a. Learning rate

The old .003 optimum was a boundary (dev 3.302 → 3.263 → 3.187).
All default searches now use .0003/.001/.003/.006/.01. If the best
rate is extreme, halve/double it and evaluate every decay there, up
to two extra probes per search. Explicit `--rates` is exact. Check
`recipes.boundary`; an interior grid winner is not a continuous or
global optimum. Fast freezes the 500K dev winner at longer horizons;
confirm retunes per horizon and aborts before test on an edge. If
needed widen the grid in a fresh directory. No new L4 LR is known.

### 1b. Literal parity

`transformerLiteral` uses the same `Literal` hashes, verified four-ID
prefix and up-to-15 continuation, zero-weight/−3 copy gate, full
log mixture and target-only scorer as `fixed`. `fixedNoTape` changes
only `literal`; `ceNoTape` supplies the missing CE cell. In `rows.held`,
`literalOffers` counts available candidates, `literalCorrect` counts
matches. Neither is a BPB saving: a wrong gated copy costs probability.

At the same seed and horizon compare **without** tape
`fixedNoTape − transformer`, and **with** tape `fixed − transformerLiteral`.
For architecture under CE use `ceNoTape − transformer` and
`ce − transformerLiteral`. For tape use `fixed − fixedNoTape` and
`transformerLiteral − transformer`; their difference tests interaction.
Negative favors the first arm. The tuned contrasts compare recipes;
use the locked-rate run for within-field causal interventions. Pulse
also has imprint, so a pulse vs fixed difference is not routing alone.

### 1c. Objective

`fixedNoNext`, `fixedNoAhead`, `fixedNoBalance`, `fixedNoBudget`
zero only .12 next-bucket CE, .04 second-bucket CE, .02 marginal
imbalance or .02 soft activity error respectively. No renormalization;
older `noNext` etc. were adaptive. Compare each minus fixed at the
**same** LR and prefix, plus CE minus fixed. Positive means removal
hurt; interactions preclude summing effects. The earlier .1926 BPB
fixed advantage over CE at ~200K is not a decomposition at 6M.
Initial proxy next/LM score-gradient norm ratios are 4.79× fixed,
3.24× pulseFixed and 2.74× pulseResonantFixed; corresponding cosines
.0049, .0573, −.0079. Magnitude does not establish generalization.

## 2. Routed factorial and the continuity hypothesis

`pulseFixed` uses the same selected drive and output matrices as
`pulseBlocks`, supervising the final pre-argmax **four** router logits
with the fixed objective (targets mod 4; activity target 1/4). This
uses the real firing scores, not a new dense prediction head. The
winning sigmoid carries the LM gradient. Auxiliary gradients reach
losing scores without executing losing projections.

`pulseBlocks` already has a shared clocked trace; the risk is overwrite
by another block in incompatible coordinates, not absence of a path.
`pulseResonance` gives each block a private trace. Only the firing
block ticks; others hold exactly. Read **before** writing, mixing half
the firing trace and half the four-trace mean (5/8 self, 1/8 each
other). BOS clears all traces, including inactive ones. This restores
40 tiny / 3,072 proxy state lanes per plane while projecting only
10 / 768. `pulseResonantFixed` crosses both changes. No new temporal
attention, token window or sign STE. Existing Triton grouped projection
and adjoints, delay, clock, scan and bridge are reused; masking and
pooling use tensor ops. The wider scan can cost bandwidth.

| arm | tiny FLOPs/ID | proxy MF/ID upper estimate at 2,048 | vs 430.886 |
|---|---:|---:|---:|
| pulseBlocks | 86,568 | 112.022 | 3.85× |
| pulseFixed | 86,848 | 112.022 | 3.85× |
| pulseResonance | 88,488 | 112.906 | 3.82× |
| pulseResonantFixed | 88,768 | 112.907 | 3.82× |

All four have 17,106 / 46,424,626 parameters. `24 × width × active
lanes × executed rows` includes forward, dX and dW; each nonempty
route rounds up separately to 32 on proxy Triton, at most 2,144
rows/plane here. Additional estimates: 280 FLOPs/ID for four fixed
terms, 3 × 16 × hidden × layers for four-bus dynamics. Short packs
can have a larger padding fraction. Check runtime `flopsPerToken`,
`totalProjectionRows`, `totalProjectionFlops` and `trainTps` rather
than extrapolating from this table. The 3.85× is vs Transformer, not
vs fixed (~2.51×); tiny pulseBlocks vs tiny fixed is only 1.30×.
At 50K vs 34.3K IDs/s, equal exposure gives just 1.46× wall. A 3×
wall win needs ≥2.06× fewer IDs at that rate; 10× needs ≥6.86×.

### Five-seed CPU results

Fresh means, lower is better. Seed 17 selects dev total BPB; seeds
101/131/151/181/211 share generated packs. First three columns use
~1.41 GF whole-pack budgets; longRemap uses equal 900 updates at .04
(75,695 IDs), not equal FLOPs. Answer counts: 688 and 128.

| model | grammar | shift | remap total / answer | longRemap total / answer |
|---|---:|---:|---:|---:|
| register | 1.2818 | 1.1489 | 1.7535 / .1068 | 2.0665 / .8072 |
| fixed | 1.8116 | 1.4434 | 2.2281 / 1.9812 | 2.2090 / 3.4827 |
| pulseBlocks | 1.3704 | 1.5345 | 2.5615 / 3.2717 | 2.2107 / 3.7227 |
| pulseFixed | 1.3927 | 1.7244 | 2.6368 / 3.5894 | 2.2140 / 3.7281 |
| pulseResonance | 1.3628 | 1.5502 | 2.6285 / 3.5508 | 2.2104 / 3.7234 |
| pulseResonantFixed | 1.3773 | 1.7633 | 2.6475 / 3.6713 | 2.2174 / 3.7355 |

| model | LR ×1000 grammar/shift/remap | steps | longRemap answers in seed order |
|---|---|---|---|
| register | 24/24/48 | 169/157/132 | .0337, 1.8779, .0331, .9353, 1.1559 |
| fixed | 48/24/24 | 170/158/133 | 3.7167, 3.0357, 3.7103, 3.7139, 3.2367 |
| pulseBlocks | 40/24/24 | 221/206/178 | 3.7027, 3.7158, 3.7387, 3.7247, 3.7317 |
| pulseFixed | 48/24/24 | 221/206/177 | 3.7217, 3.7251, 3.7366, 3.7510, 3.7062 |
| pulseResonance | 24/24/24 | 216/202/173 | 3.7108, 3.7298, 3.7433, 3.7212, 3.7121 |
| pulseResonantFixed | 24/24/24 | 216/201/173 | 3.7524, 3.7351, 3.7187, 3.7505, 3.7209 |

Restoring lane count and preventing inactive overwrite is insufficient:
resonance wins only 2/5 shift and 2/5 long-answer pairs vs pulseBlocks.
All routed long answers are worse than uniform over 12 choices
(3.585 bits). Fixed router supervision hurts shift on average in both
cells. Route choice, per-event active width and input rather than
content delay still differ from register; these runs cannot distinguish
those remaining causes. The small grammar change is not a rescue.

### Grammar audit and reproduction

Additional five-seed grammar means under the same budget: Transformer
2.1386, transformerLiteral 2.0963, bandImprint 1.4097, fixedNoTape
1.6005, ceNoTape 1.6511, ce 1.5734. Thus **fixed beats this tiny
Transformer too**, though both Transformer variants selected the
lowest LR tested (.024); these are not optimized baseline claims.
The term knockouts scored 1.5249/1.7632/1.5352/1.6456 in
next/ahead/balance/budget order. All these extra runs selected .024
except no-ahead (.048). Fixed selected .048, so the tuned differences
alone do not isolate terms. Boundary choices are common on this
historical synthetic grid; it is separate from the multiplier grid.

Holding LR at .024 and steps at 170, fixed is **1.5839** rather
than 1.8116. No-next 1.5249 (−.0589), no-ahead 1.6294 (+.0455),
no-balance 1.5352 (−.0487), no-budget 1.6456 (+.0617), CE 1.5734
(−.0104), fixedNoTape 1.6005 (+.0166). The two additional locked fits
below complete the cells already at .024/170. This is a sensitivity
check, not a replacement dev selection. The noisy one-seed LR choice
matters more here than any single knockout. Do not transfer these
directions to FineWeb.

```bash
source .venv/bin/activate
for arms in "register fixed pulseBlocks" "pulseFixed pulseResonance pulseResonantFixed"; do
  for fixture in grammar shift remap; do
    python -m slate.study --fixture "$fixture" --rates .024 .04 .048 \
      --arms $arms --seeds 101 131 151 181 211
  done
  python -m slate.study --fixture longRemap --updates 900 --rates .04 \
    --arms $arms --seeds 101 131 151 181 211
done
python -m slate.study --fixture grammar --rates .024 .04 .048 \
  --arms transformer transformerLiteral bandImprint fixedNoTape ceNoTape ce \
  --seeds 101 131 151 181 211
python -m slate.study --fixture grammar --rates .024 .04 .048 \
  --arms fixedNoNext fixedNoAhead fixedNoBalance fixedNoBudget \
  --seeds 101 131 151 181 211
python -m slate.study --fixture grammar --rates .024 --updates 170 \
  --arms fixed fixedNoAhead --seeds 101 131 151 181 211
```

## 3. Scaling decision

`--preset confirm` keeps rung 3 (about 46M parameters), **independently**
tunes each arm on seed 17 dev at 500K, 2M, 6M and 20M IDs with matrix
WD .1 by default, then tests frozen recipes from scratch on seeds
131/151/181. Test packs 65–128 avoid the diagnostic's first 32; this
is a new evaluation slice, not three independent corpora. 20M is
still only ~.43 IDs/parameter. Pick one candidate before confirmation.
Time budget: 28.5M nominal IDs × (5 dev + 3 test fits per endpoint)
× 4 models = 912M nominal IDs before additional probes. At 30K IDs/s
that is ~8.4 hours of training alone. Resume identical slices; consider
50M only after separately reviewing the curves.

For each seed and control inspect the 20M reference in `comparisons`.
Require an actual candidate endpoint at or below that BPB giving **both**
≥3× training FLOPs and ≥3× training seconds on that same hit, 3/3
seeds against every control (`paired.jointThreeX`). A later hit,
missing bracket, or a gain in only one metric does not establish the
claim. These are discrete endpoint ratios; tighten the brackets
before inferring continuous time to quality. Report throughput
separately (routed target ≥50K IDs/s). No joint result is known.

## 4. Verification and exact L4 handoff

Local CPU, PyTorch 2.6.0+cpu:

- `python -m unittest discover -s tests`: 94 run, 90 passed, 4 skipped.
  The first pass exposed score-only evaluator compatibility in tape
  diagnostics; fixed and reran the suite.
- `python -m unittest discover -s prototype`: 7 passed.
- `python -m slate.proxyCheck`: passed, including finite adjoints
  and target-only parity. Initial NLL 9.84334 pulseFixed and 9.81031
  pulseResonantFixed. No downloaded data or weights.
- Tiny fast smoke: all 12 field/routed arms and four controls at
  256/512 IDs, .01, 48 fits and 48 control/candidate pairs completed.
  Tiny confirm smoke, transformerLiteral vs pulseResonantFixed at
  256/512 IDs, three seeds: completed, zero joint hits. This checks
  wiring only. A single-rate confirm test rejects a boundary before
  any test fit. CPU preflight is **not** Triton validation.

Use only the approved, prepared L4 environment in `README_SMOKE.md`,
with NumPy. Require `preflight.json` → `triton: true` and `round7`.
The gate compares FP32/BF16 outputs and gradients including partial
and empty grouped projections, packed model loss vs scalar oracle,
literal target vs full scorer, and four-bus carry/reset. Tiny full-model
checks use small dimensions; separate 128-wide event planes exercise
the actual grouped Triton path. CUDA parity and throughput remain
unverified. Fresh directories; repeat unchanged arguments for each
approved one-hour slice. Check fast LR boundaries before continuing.

```bash
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformer transformerLiteral bandImprint full \
  --arms fixed fixedNoTape ce ceNoTape pulseBlocks pulseFixed pulseResonance pulseResonantFixed \
  --evalPacks 32 --discardWeights --seconds 3480 --out runs/slate-v4/r7-fast
```

For within-field attribution only; the forced-rate control here must
not replace the tuned baselines above:

```bash
fixedRate=$(python3 -c 'import json; print(json.load(open("runs/slate-v4/r7-fast/summary.json"))["recipes"]["fixed-500000"]["rate"])')
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformerLiteral --rates "$fixedRate" \
  --arms fixed ce fixedNoTape ceNoTape fixedNoNext fixedNoAhead fixedNoBalance fixedNoBudget \
  --evalPacks 32 --discardWeights --seconds 3480 --out runs/slate-v4/r7-terms
```

Example confirmation (replace `pulseFixed` once with the selected arm):

```bash
winner=pulseFixed
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --preset confirm --rung 3 --controls transformer transformerLiteral bandImprint \
  --arms "$winner" --evalPacks 64 --discardWeights --seconds 3480 \
  --out "runs/slate-v4/r7-confirm-${winner}"
```
