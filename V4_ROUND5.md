# Slate v4 round 5 — can a pair of registers outlive a window?

**No 3× result and no default change.** The useful signal is delayed:
`duetPrior` learned long-gap associations at 900 updates (1.296 answer
bits/byte vs 3.734 for `bankBare`, five paired wins), but not at the
original compute ceiling. It did not clear the short-gap or language
targets. All new measurements are generated-data CPU FP32 on PyTorch
2.6.0+cpu. No GPU, cloud or FineWeb-Edu runs.

## 1. Persistent Tron state and the three quality targets

`slate/duet.py` trades the grid and tape for two soft-addressed scalar
registers per lane. A single dense drive from RMS-normalized input
produces value v, signed key k and independent read query q. The two
addresses are opposite poles with asymmetric write biases:

```
wA = sigmoid( k + 1)        wB = sigmoid(-k - 3)
A' = (1-wA) A + wA v       B' = (1-wB) B + wB v
r  = sigmoid(q)            read(A,B) = B + r (A-B)
```

These are learned content partitions via the key projection, not a
search over cached tokens. Each write replaces its own fraction of the
old content (erase and write tied, read independent). At k=0 the initial
keep factors are .269 and .953. There is no hard expiry, but interference
and decay still limit usable memory. Reset zeroes the old pair before
either reading or writing. A dense output projection mixes lanes into
the residual. No positional lookup, attention, FFN block or auxiliary
loss. The core stream carry is 2H FP32 numbers/plane, 144 KiB at 6×3072
regardless of prefix length. Training history is linear in pack length.

`duetPrior` reads **before** updating. `duetLinear` reads after the write
(still nonlinear routing); `duet` adds v·SiLU(q) to that response.
`Copy` adds the existing recent-token imprint, not a change to the slots.
`duetStack` doubles depth and halves width so the second plane can write
contextual keys. `latch` is the single-clock gated comparator.

### Paired results

Seed 17 selects lowest **total dev BPB** separately per arm and fixture
from .024/.040/.048. Test means over 101/131/151/181/211 with fixed data
and order; 32 dev and 32 test packs. LR codes below in column order
(24 means .024; 24 and 48 are boundaries, not established optima).
Round 4 whole-pack ceiling ~1.4113 GFLOPs per fit, estimated not profiled.
17,109–17,425 parameters (17,152 for plain Duets, 17,201 with imprint).
Multiple exploratory comparisons on reused documents, not qualification.

| Arm | Grammar | Shift | Remap total / answer | longRemap total / answer | LR ×1000 |
|---|---:|---:|---:|---:|---|
| bandImprint | 1.4097 | 1.3250 | 1.7421 / .0418 | 2.2744 / 4.0790 | 24/24/24/40 |
| mambaImprint | 1.3254 | 1.2212 | 2.1326 / 1.6690 | 2.2485 / 3.8185 | 24/24/40/24 |
| register | 1.2818 | 1.1489 | 1.7535 / .1068 | 2.2302 / 3.8641 | 24/24/48/24 |
| bankBare | 1.4143 | 1.2933 | 1.7352 / .0257 | 2.2786 / 4.2174 | 24/24/40/48 |
| bankPlain | 1.4717 | 1.3133 | 1.7940 / .2242 | 2.2727 / 4.2446 | 24/24/24/24 |
| bankFast | 1.3247 | 1.2764 | 1.7477 / .0689 | 2.2660 / 4.0358 | 24/40/40/48 |
| latch | 1.3328 | 1.2676 | 1.9195 / .7347 | 2.2290 / 3.8368 | 48/40/48/40 |
| duet | 1.6726 | 1.7442 | 2.3350 / 2.3879 | 2.2292 / 3.9245 | 24/48/48/40 |
| duetCopy | 1.3455 | 1.7331 | 2.5033 / 3.0492 | 2.2320 / 3.9171 | 48/48/48/48 |
| duetLinear | 1.4038 | 1.3217 | 1.8429 / .3834 | 2.2327 / 3.9315 | 48/48/48/48 |
| duetPrior | 1.3276 | 1.2555 | 1.7942 / .2048 | 2.2306 / 3.9430 | 24/24/48/40 |
| duetPriorCopy | 1.3440 | 1.2422 | 1.8161 / .2903 | 2.2309 / 3.8781 | 48/40/40/24 |
| duetStack | 1.3589 | 1.2804 | 2.2383 / 2.0082 | 2.2337 / 4.0267 | 40/48/24/48 |

`duetPrior` beats `bankBare` 5/5 on Grammar, 4/5 on Shift but loses
to `register` 3/5 and 5/5 respectively. Short Remap fails on **both**
mean and median. No claim based on the best seed:

| Remap total | 101 | 131 | 151 | 181 | 211 | median |
|---|---:|---:|---:|---:|---:|---:|
| duetPrior | 1.7546 | 1.8402 | 1.8325 | 1.7687 | 1.7749 | 1.7749 |
| bankBare | 1.7281 | 1.7438 | 1.7378 | 1.7327 | 1.7334 | 1.7334 |
| bandImprint | 1.7436 | 1.7445 | 1.7320 | 1.7371 | 1.7535 | 1.7436 |

## 2. Can a window cheat?

`longRemap` keeps the two independent 12-way permutations from Remap.
Each document has two clauses: upper key, lower key, 24–48 independent
digits from 0–3, `=`, mapped upper and lower answers, `;`. Raw bytes are
IDs; no merges or truncation. The single tiny bank plane sees only 8
past IDs. Neither key is visible at either prediction, even with the
first answer teacher-forced. This is not a general bound on stacked
windows. Test: 128 labels / 2,628 bytes vs short 688 / 2,779.
Uniform **given the correct answer alphabet** costs log₂12 = 3.585.
Every arm in the primary screen is worse on average. Lower total BPB
can come from predicting digit runs and delimiters alone.

Follow-up: 900 independent-schedule updates, .040 fixed for everyone,
75,695 training IDs each, same five seeds. Equal exposure, **not** an
iso-FLOP comparison. Columns by seed are answer BPB.

| Arm | GF | total | answer | 101 | 131 | 151 | 181 | 211 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| duetPrior | 8.493 | 2.1018 | 1.2960 | 1.855 | 1.465 | 1.874 | .068 | 1.218 |
| bankBare | 8.627 | 2.2349 | 3.7336 | 3.720 | 3.733 | 3.755 | 3.726 | 3.734 |
| bandImprint | 8.709 | 2.2302 | 3.7165 | 3.718 | 3.725 | 3.703 | 3.719 | 3.717 |
| register | 8.541 | 2.0665 | .8072 | .034 | 1.878 | .033 | .935 | 1.156 |
| mambaImprint | 8.776 | 2.1913 | 3.4765 | 3.708 | 3.714 | 3.717 | 2.750 | 3.493 |

The median `duetPrior` answer was 1.465; the .068 seed is atypical.
All five were below the uniform benchmark. This supports persistent
information transfer, not perfect two-key recall or arbitrary context.
`register` still wins 3/5 pairs on both metrics and has the better mean.
Long retrieval does not require this particular two-slot design.

## 3. Why bankBare lost

Replayed the ten additional Round 4 seeds at frozen rates. For each
pair compute non-answer difference as
`(2779 × Δtotal − 688 × Δanswer) / 2091`, bank minus band:

| Seed | Δtotal | Δanswer | Δother |
|---|---:|---:|---:|
|223|+.00721|−.02170|+.01672|
|227|+.01142|−.02434|+.02318|
|229|+.00672|+.00013|+.00889|
|233|−.00319|−.02657|+.00450|
|239|+.00729|−.00464|+.01122|
|241|−.05803|−.33078|+.03172|
|251|+.01092|+.01008|+.01119|
|257|−.00630|+.00145|−.00885|
|263|−.39384|−1.60643|+.00514|
|269|+.00347|−.02114|+.01156|

Bank wins answers 7/10 but loses the other 75% of bytes in 9/10
(median penalty .01120). That penalty occurs in **all six** total
losses; four lose despite better answers. Median paired total +.00509,
mean −.04143 driven by band failures. This localizes the deficit without
assuming that the FFN caused it.

| Matched .024 intervention | Grammar | Shift |
|---|---:|---:|
| bankBare | 1.4143 | 1.2933 |
| remove QK RMS (bankPlain) | 1.4717 | 1.3133 |
| retain RMS, initialize age slopes (bankFast) | 1.3247 | 1.2255 |
| duetLinear | 1.4011 | 1.3454 |
| add current gated product (duet) | 1.6726 | 1.7555 |
| instead read before writing (duetPrior) | 1.3276 | 1.2555 |
| register | 1.2818 | 1.1489 |

The strongest isolated bank effect is **recency initialization**. Age
slopes alone recover .0896/.0678 of the .1325/.1444 deficit, 5/5
improvements on each task with identical compute. Removing normalization
worsens both means. Recency is not universally better: on short Remap
at .040 `bankFast` worsens total by .0126 and answers by .0432.
Within Duet the pre-write read improves both tasks 5/5 over post-write
at identical LR and updates: the residual already supplies the current
token, and reading after replacement dilutes the previous one. The
extra gated product loses 5/5 on both; stacking narrower planes also
fails to close the gap. This does not isolate a full SwiGLU block or
separate register's taps, tape and imprint. Keep register as the bar.

## 4. Fast multiplier screen

[Commands and costs](README_SMOKE.md#round-5--approved-l4-only-fresh-directories).
`--preset fast` tunes each arm only on the 500K endpoint, then freezes
that recipe across three independent cosine horizons. At 30K IDs/s,
30M training IDs cost ~1,000 seconds before setup and evaluation. The
20–25 minute goal is a projection. A tiny CPU integration test checks
18 fits, dev isolation and recipe reuse. Confirmation restores per-budget
LR × WD tuning and three paired test seeds. No L4 crossings measured.

| Rung | duetPrior params | Transformer params | Estimated train MF/ID: prior / Transformer / bandImprint |
|---|---:|---:|---:|
|1|21,233,664|21,107,200|128.17 / 178.40 / 131.07|
|2|33,816,576|33,563,136|204.19 / 304.64 / 209.98|
|3|46,399,488|46,019,072|280.21 / 430.89 / 288.89|

Meta counts, 2048-ID pack. Per plane forward estimate 8DH projections
+ 8D residual/norm + 27H routing (30H with current SiLU), common head,
3× training approximation. Not calibrated for scan overhead or backward
recomputation. At rung 3 even the larger arithmetic ratio is only 1.54×;
at 35K vs 34.4K IDs/s the candidate would need roughly 34% or fewer
of the reference IDs to make 3× wall time. Apply [SLATE_GATES.md](SLATE_GATES.md)
before any claim; the depth ladder is not the qualification ladder.

## 5. Throughput and verification

`duetTiles` uses 16 adjacent lanes per program, 32 time rows per tile,
two FP32 affine prefix scans and carry between tiles. A virtual row at
−1 handles initial state. Pre-write mode evaluates query t+1 against
state t, masking document starts. Backward scans in reverse with the
**next** keep factor, recomputes gates from the drive and prior state,
and writes gradients without atomics. No expanded token-pair matrix.
FP32 history alone costs 48 MiB per plane at 2048×3072. Bandwidth,
scan occupancy and the sequential tile loop are unmeasured risks.

Preflight checks dispatch, outputs, carry, incoming-state and drive
gradients in FP32 and BF16, with partial tiles and interior resets.
CPU tests additionally check a serial recurrence and its autograd
derivatives, chunk continuation, reset isolation and a 70-step gradient.
CPU fallback is **not** Triton parity. No compilation, GPU timing or
evidence of ≥35K L4 IDs/s. CPU studies overlapped; their throughput
is not a controlled benchmark.

75 tests discovered, 71 passed, four GPU skips; prototype 7/7.
`proxyCheck` passed target-only agreement and finite gradients on all
arms it checks. Initial nats/ID on its 96 generated IDs: duet 9.75310,
Linear 9.79295, Copy 9.80068, Prior 9.79414, Stack 9.79446, PriorCopy
9.84172. These are initialization checks, not trained BPB.

### Reproduction (offline)

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m unittest discover -s prototype -v
python -m slate.proxyCheck
seeds="101 131 151 181 211"
for fixture in grammar shift remap longRemap; do
  python -m slate.study --fixture "$fixture" --rates .024 .04 .048 --seeds $seeds \
    --arms bandImprint mambaImprint register bankBare bankPlain bankFast latch \
    duet duetLinear duetCopy duetPrior duetPriorCopy duetStack
done
for fixture in grammar shift; do
  python -m slate.study --fixture "$fixture" --rates .024 --seeds $seeds \
    --arms duetLinear duet bankFast
done
extra="223 227 229 233 239 241 251 257 263 269"
python -m slate.study --fixture remap --rates .04 --seeds $extra --arms bankBare
python -m slate.study --fixture remap --rates .024 --seeds $extra --arms bandImprint
python -m slate.study --fixture longRemap --updates 900 --rates .04 --seeds $seeds \
  --arms duetPrior bankBare bandImprint register mambaImprint
```
