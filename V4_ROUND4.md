# Slate v4 round 4 — what to retain

**No demonstrated 3× multiplier or new default.** The new strictly-past
bank wins the five-seed variable-gap comparison on both metrics. It loses
Shift and Grammar to register. All new runs here used CPU FP32, PyTorch
2.6.0+cpu and generated inputs. The only FineWeb-Edu numbers below are
the supplied pre-round-3 L4 results; no raw L4 trial logs or new GPU
measurements underpin this report.

Unless noted, `slate.study` uses round 3's ~1.4113 GFLOP ceiling, whole
training packs, one thread, fixed data/order, 32 dev and 32 test packs.
Seed 17 sees dev; means on 101/131/151/181/211. Paired seeds vary
initialization, not documents. Same fixtures as earlier rounds, multiple
architecture comparisons, small differences: exploratory, not independent
data validation. FLOPs are the training ledger, not counters.

## 1. Fixed vs adaptive, including register

The reported 3.1495 → 2.9912 is a **0.1583 BPB** difference. Fixed and
default are the same 9×2048 model (512 wide, 32 sites, top 8, rank-8
lag, literal tape). They differ only in how training injects final-plane
score gradients. `fixed` always uses .12 next-ID-mod-32 CE, .04 second
target CE, .02 demand balance and .02 activity budget. `adaptive` rejects
nonpositive dot products with the LM score gradient and caps accepted
terms to their share of a 20% norm budget. This is local score alignment,
not full parameter alignment. It can suppress a useful learning signal
when the sparse LM path is weak. Register uses 6×3072, staggered FIR,
private undelayed writes, imprint plus tape and normally CE alone.

Proxy check, seed 17, first 96 generated IDs, documents 41+55, same
initialization inside each family:

| Arm | LM score norm | next norm | next cosine | next weight | ahead weight |
|---|---:|---:|---:|---:|---:|
| default | .002532 | .101006 | .00490 | .003008 | .000987 |
| fixed | .002532 | .101006 | .00490 | .120000 | .040000 |
| registerAdaptive | .001989 | .101526 | .00352 | .002351 | .000776 |
| registerFixed | .001989 | .101526 | .00352 | .120000 | .040000 |

Thus on this pack the fixed next gradient alone has 4.79× the LM score
norm vs .12× for adaptive. Balance was vetoed on default (cosine −.0264).
The initial NLLs are identical within each family. This supports a
stronger early predictive signal, **not** causation on FineWeb. One
selected seed with no per-LR trace cannot separate that from LR, data or
early optimization. Compare the r4-loss JSONLs at common rates, checking
`nextWeight`, `nextCos`, `ceFieldNorm`, clipping and dev trajectories
before attributing the L4 gap. JSONLs log training, not per-step dev;
use separate endpoints for held-out trajectories.

| Test BPB, matched .024 | Grammar | Shift |
|---|---:|---:|
| default | 1.5784 | 1.4102 |
| fixed | 1.5839 | 1.4434 |
| isolated | 1.6382 | 1.3944 |
| register | 1.2818 | 1.1489 |
| registerSelf | 1.2916 | 1.1579 |
| registerAdaptive | 1.2938 | 1.1676 |
| registerFixed | 1.2816 | 1.1551 |
| bankBare | 1.4143 | 1.2933 |
| bankNorm | 1.3700 | 1.2796 |
| bankFade | 1.3568 | 1.2201 |
| bankFast | 1.3247 | 1.2255 |

Fixed did not replicate the L4 advantage here. With register it is flat
on Grammar, slightly worse on Shift and worse on Remap at .048 (1.7628 /
.1272 answers vs CE 1.7535 / .1068). No evidence of compounding.

## 2. Are the spatial edges doing useful work?

The supplied isolated 3.0882 beats default and trails transport 3.0536
by .0346; transport also changes the stencil. Never infer a percentage
of work from BPB ratios. At matched LR default beats isolated on Grammar
but loses Shift. Register beats registerSelf by .0090 on Shift (3/5)
and .0098 on Grammar (2/5). Remap .048: 1.7535 vs 1.7776 (3/5),
including one isolated failure at 1.8975. No decisive geometry effect.
Whole-pack rounding gives isolated variants up to one extra update here.

`latch` removes site scores, top-k, stencil, delay, tape and auxiliary
diagnostics. It spends the projection on a current-state gated recurrent
read. `bank` instead stores separate address/value pairs in age slots
and learns per-head age biases. At t, only the preceding 8 IDs (proxy
32) can respond. The current ID already has the residual. At a reset
there is no response; the history ages out in bounded space. This is
**local attention**, not proof of a new attention-free mechanism. There
is no FFN, recurrent scan or spatial grid in this arm. Five heads of 9
channels at tiny, 48 of 64 at proxy. The budget goes into a wide
projection and parallel reads. It cannot replace long-term memory.

## 3. Remap and LR stability

The old clock was already input-dependent: `decay` is a learned per-lane
projection, not a constant. But `sigmoid(decay-1)` ties forgetting and
writing; each subsequent write attenuates the old value. There is no
query over separate past keys. Stored pairs avoid destructive averaging
inside the window. `bankBare` also applies headwise RMS to Q and K,
bounding scaled dot products by √headWidth before learned age bias, and
drops imprint. `bankNorm` retains imprint. `bankFade` and `bankFast`
initialize different heads with age penalties 0…1 per step, with and
without imprint. `Cold` means readout std .1, `Chill` also normalizes.

| Arm | Dev-selected LR | Overall | Answer BPB |
|---|---:|---:|---:|
| bandImprint | .024 | 1.7421 | .0418 |
| register | .096 | 1.8165 | .2410 |
| registerSelf | .096 | 1.8856 | .4960 |
| latch | .096 | 1.8069 | .2135 |
| bank | .024 | 1.7616 | .0825 |
| bankPlain (no imprint) | .024 | 1.7940 | .2242 |
| bankCold | .024 | 1.7860 | .1826 |
| bankChill | .048 | 1.7436 | .0347 |
| bankNorm | .048 | 1.7480 | .0238 |
| bankFade | .040 | 1.7455 | .0538 |
| bankFast | .040 | 1.7477 | .0689 |
| **bankBare** | **.040** | **1.7352** | **.0257** |

Grids below. Same eight rates for the primary pair. BankBare used
17,109 parameters, 130 updates, 12,325 IDs and 1.40464 GFLOPs;
bandImprint 17,425, 129, 12,260 and 1.41059. 2,779 test bytes, two
transformed labels per clause; selection by **total** dev BPB. The
control actually had lower dev BPB (1.7182 vs 1.7289).

| Seed | bankBare total / answers | bandImprint total / answers |
|---|---:|---:|
| 101 | 1.7281 / .0156 | 1.7436 / .0306 |
| 131 | 1.7438 / .0389 | 1.7445 / .0650 |
| 151 | 1.7378 / .0253 | 1.7320 / .0339 |
| 181 | 1.7327 / .0171 | 1.7371 / .0449 |
| 211 | 1.7334 / .0315 | 1.7535 / .0345 |

Paired total difference −.00695 ± .01067 (sample SD), 4/5; answers
5/5. **Ten additional seeds**, recipes frozen: 1.7393 / .0304 vs
1.7807 / .2328. Only 4/10 total and 7/10 answer wins. Median paired
total difference **+.00509**; the mean (−.04143 ± .12551) depends on
band failures at 241 and 263 (1.8071 and 2.1241). More consistent on
this sample, not a reliable median total improvement.

Register's dev improvement .048→.096 (1.7835→1.7775) hid answer
failures .655 and .368 on seeds 101 and 151. Tiny dev advantages on
one initialization do not estimate tail risk. On bankBare the old
four-rate grid and adding .096/.192 both select .048 (dev 1.7324,
1.7354, 2.4339 respectively); replication .048 gave 1.7338 / .0184.
Adding .032/.040 selected .040, slightly worse; we keep it. Forcing
.096 still hurts (1.7636 / .0623); normalization is not immunity.
With imprint bankNorm was nearly flat .048→.096 (1.7480→1.7482).
Exploratory .018 checks (bankNorm 1.7418 / .0565, bank 1.7591 / .0792)
were not included in selection. A preliminary 48-channel self-inclusive
bank missed parameter tolerance and scored 1.7566 / .0532; excluded.

## 4. Transformer audit and compute multiplier

The old reference already used pre-RMSNorm, RoPE, SDPA, SwiGLU, tied
dictionary with a learned readout, AdamW (.9,.95), clipping at 1, 3%
warmup and cosine to 10% of peak. It fixed matrix WD at .1. Its 1024-ID
window uses a **dense** 2048-pack mask; actual ledger pairs scale as
pack length squared. The 139,175 vs 200,354 IDs at 5.65e13 estimated
FLOPs are not equal exposure. Even using the supplied rates, those
updates take ~4.05 vs ~7.62 seconds; neither ratio is time to target.
The new packed control skips unnecessary streaming KV clones and norms.

`slate.multiplier` tunes LR × matrix WD per arm, depth and token budget
on seed 17 dev only, then freezes all recipes before independent paired
test fits. Bias/vector WD stays zero. Independent cosine horizons, no
mid-schedule snapshots. Same greedy whole-pack token prefixes, hashed
disjoint documents, train-only tokenizer, pinned input fingerprint.
`bandImprint` is a second strong local Transformer control (128-ID
window, 32-query blocks, recent mixture). Include both; do not select
the easier reference. `full` is also available. See [exact commands and
cost warning](README_SMOKE.md). Boundary rates require a new sweep.

| Depth rung | Transformer params | bankBare params | Dense / bandImprint / bankBare MF per ID at 2048 |
|---|---:|---:|---:|
| 1 | 21,107,200 | 21,242,880 | 178.40 / 131.07 / 130.25 |
| 2 | 33,563,136 | 33,835,008 | 304.64 / 209.98 / 208.36 |
| 3 | 46,019,072 | 46,427,136 | 430.89 / 288.89 / 286.46 |

Fixed width/vocab; 4/8/12 Transformer layers vs 2/4/6 bank planes.
Counts measured on meta. Bank ledger per plane forward per ID:
8DH projections, (4H+6 heads)×span routing, H scale, 8D residual/norm
allowance and 8H if QK normalized, then common head and 3× training.
No optimizer FLOPs, bandwidth or hardware calibration. Do not infer 3×
from arithmetic alone.

For each seed and each control endpoint BPB, find the least-FLOP observed
candidate meeting or beating it. Use **that same run** for both denominators.
Numerators are the minimum observed qualifying reference FLOPs and
seconds separately, avoiding credit for a regressing reference. No hit
means unknown, not interpolation. These discrete ratios can overstate
continuous speedup between coarse samples. `totalSeconds` sums synchronized
training steps including unpack, backward and optimizer, excluding
setup, checkpoint writes, evaluation and tuning. Not billed time or
kernel-only timing. Require repeat brackets, calibrated FLOPs, larger
independent data and [qualification gates](SLATE_GATES.md). Offline
integration test ran 28 fits at 256/512-ID ceilings, two rates × two WD,
three confirmation seeds, verified split selection and resume; no L4 claim.

## 5. Efficiency and verification

`slate/banks.py` fuses strided query reads, masked dot products, age
bias, softmax and value reduction. Backward saves probabilities, computes
query and score derivatives, then gathers by source for K/V (no atomics
or expanded T×span×H gradient). It still reads overlapping windows and
materializes normalized QK; bandwidth may dominate. GPU preflight checks
dispatch, resets, partial rows and gradients vs SDPA. **Not compiled
or timed here**. The supplied 26.3K→34.4K target requires +30.8% throughput.

One-thread Grammar, 64 updates, .012, 4,775 training IDs, optimizer
included. Median IDs/s over five seeds, short noisy CPU runs:

| Arm | BPB | IDs/s | Reordered repeat |
|---|---:|---:|---:|
| register | 1.8060 | 11,299 | 11,774 |
| registerSelf | 1.8067 | 11,933 | 12,213 |
| latch | 1.8741 | 19,501 | 19,623 |
| bankBare | 2.5020 | 16,912 | 28,543 |
| bankNorm | 2.2792 | 13,393 | 23,120 |
| band | 2.3229 | 27,339 | 26,955 |
| bandImprint | 1.9914 | 21,812 | 21,610 |

Removing only the edges saved little. Full replacement bought speed
but gave up early Grammar quality. BankBare was 1.50–2.42× register,
but faster than band only once; the first timing overlapped other
experiments. No general throughput victory.

Proxy CPU forward, gathered vs target-only and finite gradients on all
parameters: default/fixed 46,511,169 (9.68768 nats/ID), register,
registerFixed and registerAdaptive 46,511,026 (9.85844), latch
46,399,537 (9.83296). Bank with imprint 46,427,185 (bank 9.78154,
Norm 9.78068, Fade 9.77841, Cold 9.74689, Chill 9.74678); without
46,427,136 (Bare 9.73310, Fast 9.73083, Plain 9.73396). Sanity only.
69 tests discovered, 65 passed, four GPU-only skips; prototype 7/7.

### CPU reproduction

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m unittest discover -s prototype -v
python -m slate.proxyCheck
seeds="101 131 151 181 211"
for fixture in grammar shift; do
  python -m slate.study --fixture "$fixture" --rates .024 --seeds $seeds \
    --arms default fixed isolated register registerSelf registerAdaptive registerFixed bankBare bankNorm bankFade bankFast
done
python -m slate.study --fixture remap --rates .006 .012 .024 .032 .04 .048 .096 .192 \
  --arms bandImprint bankBare bankNorm bankFade bankFast bankChill --seeds $seeds
python -m slate.study --fixture remap --rates .006 .012 .024 .048 .096 .192 \
  --arms bank bankPlain bankCold latch --seeds $seeds
python -m slate.study --fixture remap --rates .024 .048 .096 .192 --arms register registerSelf --seeds $seeds
python -m slate.study --fixture remap --rates .048 --arms register registerFixed registerSelf bankBare --seeds $seeds
python -m slate.study --fixture remap --rates .096 --arms bankNorm bankBare --seeds $seeds
extra="223 227 229 233 239 241 251 257 263 269"
python -m slate.study --fixture remap --rates .04 --arms bankBare --seeds $extra
python -m slate.study --fixture remap --rates .024 --arms bandImprint --seeds $extra
python -m slate.study --updates 64 --rates .012 --seeds $seeds \
  --arms band bandImprint register registerSelf latch bankBare bankNorm
python -m slate.study --updates 64 --rates .012 --seeds $seeds \
  --arms bankBare band register bankNorm bandImprint latch registerSelf
```
