# Slate v4 Round 6 — review of Round 5

## 1. Retire duetPrior as a candidate

`slate/duet.py:duetRead` interpolates two scalar traces with sigmoid
writes and reads the previous pair. It is a gated EMA control. Round 5
five-seed means (lower is better):

| arm | grammar | shift | remap total | longRemap answer, 900 updates |
|---|---:|---:|---:|---:|
| register | 1.2818 | 1.1489 | 1.7535 | .8072 |
| duetPrior | 1.3276 | 1.2555 | 1.7942 | 1.2960 |

It loses all four comparisons. At 2048 IDs, 430.89/280.21 = 1.54×
estimated training arithmetic, not a measured multiplier to equal BPB.

## 2. What qualifies as a new mechanism

The v1 firing and directed-root dynamics and v2 active clusters and
local plasticity motivate two tests: does an event actually remove
matrix products, and can an event change a persistent connection that
subsequent ordinary tokens cannot erase? A mask after projection fails
the first test. A leaky interpolation, token cache or query-weighted
sum of past values fails the second. No paper or engine files exported.

## 3. The inversion: what the comparisons identify

Seed 17, 56.5 TFLOP runs from Misbah's notes. L4-01/fields and Round 3
are separate screens. Costs below are freshly evaluated `packCost`
MFLOP/ID at 2048 IDs, **not** measured hardware work or actual pack sizes.

| arm | held-out BPB | estimated MF/ID |
|---|---:|---:|
| fixed | 2.9912 | 280.746 |
| transport | 3.0536 | 280.746 |
| isolated | 3.0882 | 280.621 |
| default | 3.1495 | 280.746 |
| ce | 3.1838 | 280.744 |
| broadPhase | 3.1274 | 280.751 |
| register | 3.2778 / 3.2787 | 280.806 |
| registerSelf | 3.2660 | same private write, no edges |
| transformer | 3.3571 | 430.886 |

**(a) Loss.** `experiments.grid` changes only the objective between
`ce`, `default` and `fixed`. The 9×2048 planes have a rank-8 previous
input path, literal tape, no imprint. `fixed` injects next and second
target bucket gradients (.12/.04), balance and activity (.02 each)
at final-plane scores. Adaptive `default` filters by alignment and caps
norms. `transport` and `isolated` inherit adaptive, **not fixed**.
On the CPU proxy check, fixed and CE start at 9.68768 nats/ID and
46,511,169 parameters. Fixed next alone has .12×.1010064/.0025319 =
4.79× the LM score-gradient norm, cosine .004904. This is a strong
signal, not evidence that its direction improves held-out language.
The logged fixed–CE difference is −.1926, fixed–adaptive −.1583.
No individual term is identified. In particular CE itself beats
register by .0940 across screens. Removing edges beats default by
.0613; spatial transmission is not necessary for that lead.

**(b) Write path.** `planar.FieldPlane` routes top 8 of 32 sites
after dense drive, with sigmoid pulse and strength. Both broadPhase
and register use 6×3072, four staggered unit-initialized delay taps,
CE only, imprint plus tape, no bridge, same .35 readout setting,
same residual scaling and exactly 46,511,026 parameters. Unlike fixed,
they add lag to projected content, not normalized input. Both transmit
that field and read prior traces. Only the register flag differs:
it writes *all* undelayed content instead of transmitted field and
`fields.coefficients` shifts the write logit by −1 (zero-logit rate
.269 vs .500). Inactive lanes can now write. Both CPU and Triton
implement this shift. No auxiliary loss was removed from broadPhase.

Fresh CPU factorial at initialization: reseed 17 per proxy model,
verify every state-dict tensor equal, use `proxyCheck` IDs 0…95
split 41+55, override only the last `coefficients` argument to
toggle the clock independently. No optimization.

| write | logit offset | NLL nats/ID | final trace norm |
|---|---:|---:|---:|
| field | 0 | 9.83576 | 18.021 |
| field | −1 | 9.80472 | 13.578 |
| private | 0 | 9.85161 | 49.762 |
| private | −1 | 9.85844 | 36.658 |

Private writes increase trace norm at either clock; slowing the clock
reduces it. This isolates an effect on state scale, not the cause of
trained BPB. The joint change costs .1504 BPB on L4 vs broadPhase
but improves tiny Shift from 1.330 to 1.149 (Round 3). Tiny uses one
40-lane phase plane, 16 taps and 2/4 firing, not six planes and 8/32.
Round 4 adding fixed loss to register changed tiny Grammar/Shift from
1.2818/1.1489 to 1.2816/1.1551. The rankings do not transfer.

**(c) Exposure.** Register adds 3×6×3072 = 55,296 FLOPs/ID over
broadPhase (0.020%); both got 127 steps and ~200K IDs. This is not
a meaningful token advantage. Transformer got 87 steps and ~139K IDs:
~1.44× more IDs for Slate, not 3×. Attention cost varies with pack
length. Fixed versus Round 3 Transformer is −.3659 BPB across screens,
not a paired scaling result. To separate causes requires the four
write/clock cells and loss knockouts at common LR, data order and
seeds, evaluated at equal IDs and equal compute beyond 127 updates.
Selected endpoints alone cannot determine those effects.

## 4. Two swings and their failure criteria

**A.** The dense plane products alone cost 3×8×512×6×3072 =
226.49 MF/ID. The common dense head costs ~52.15 MF/ID. At 2048
IDs the 3× ceiling is 143.63 MF/ID. Even perfect stencil skipping
cannot reach it. Firing one quarter of the projection blocks would
leave ~34.9 MF/ID for routing, field work and padding. Count actual
executed tiles including backward; test 45K IDs/s separately.

**B.** Test persistent, discrete root changes against the .8072
answer baseline, with no-write distractor and document-reset checks.
Report total BPB too. Neither swing has a measured win yet.

## 5. Verification status

The numbers above are prior screens and fresh CPU diagnostics, not
new five-seed training. New arms, paired runs, fused adjoint checks and
fast-preset commands remain outstanding. GPU parity, throughput and
iso-quality crossings require a separate L4 run.

## 6. Implementation and decision

**PulseBlocks meets the projection budget; neither arm beats register on
the CPU yardstick.** Do not combine them: RootLock lost all five paired
longRemap answer comparisons, even though its no-write and reset tests
pass. No L4 measurement was made.

Both arms use input delays, CE, imprint and literal tape. These are new
architectures, not single-flag ablations of register's staggered content
path. Tiny has one 40-lane plane with 16 taps; proxy has six 3,072-lane
planes with four taps.

- `pulseBlocks`: a four-score linear router picks one block per ID before
  either large projection. Its winning sigmoid scales the response.
  The selected drive produces value, gate and clock on a shared quarter-width
  register bus. The same route selects the output matrix. CPU groups rows;
  Triton gathers sorted row indices and writes in original order. Empty
  groups do no matrix products; dW still materializes zero gradients.
- `rootLock`: dense drive, read `value + gate * previousConnection`, then
  replace the connection with `sign(value)` only when trigger > .5 and
  free. Each write blocks the next eight IDs. A reset clears the sign
  and clock before reading. No elapsed-time decay, interpolation or
  attention. The backward pass uses identity straight-through derivatives
  for sign and the free threshold, not derivatives through the clock.
  An ordinary distractor can still learn to fire once free; guaranteed
  persistence without writes does not imply learned write selectivity.

## 7. Paired CPU study

Five-seed arithmetic means, lower is better. Seeds 101, 131, 151, 181,
211 share generated packs. Grammar, shift and remap use the Round 5
whole-pack compute ceiling (~1.41 GF per trial), selecting LR on seed
17 dev **total** BPB only. Last column: separate 900-update cosine
schedule at .04, 75,695 IDs each, equal exposure not equal compute.
Remap has 688 test answers and longRemap 128; grammar and shift have
no answer-only split.

| arm | grammar | shift | remap total / answer | longRemap total / answer |
|---|---:|---:|---:|---:|
| register | 1.2818 | 1.1489 | 1.7535 / .1068 | 2.0665 / .8072 |
| fixed | 1.8116 | 1.4434 | 2.2281 / 1.9812 | 2.2090 / 3.4827 |
| pulseBlocks | 1.3704 | 1.5345 | 2.5615 / 3.2717 | 2.2107 / 3.7227 |
| rootLock | 1.7853 | 1.4646 | 2.6168 / 3.5445 | 2.5961 / 6.4701 |

| arm | LR ×1000 (grammar/shift/remap) | updates | longRemap answers in seed order |
|---|---|---|---|
| register | 24/24/48 | 169/157/132 | .0337, 1.8779, .0331, .9353, 1.1559 |
| fixed | 48/24/24 | 170/158/133 | 3.7167, 3.0357, 3.7103, 3.7139, 3.2367 |
| pulseBlocks | 40/24/24 | 221/206/178 | 3.7027, 3.7158, 3.7387, 3.7247, 3.7317 |
| rootLock | 48/40/40 | 172/159/135 | 6.3510, 6.0962, 6.5778, 7.6074, 5.7181 |

Several LR choices hit grid boundaries. RootLock grammar includes seed
181 at 3.4849; no outlier was removed. The longRemap total hides a large
answer deficit for both candidates.

```bash
source .venv/bin/activate
for arms in "register fixed" "pulseBlocks rootLock"; do
  for fixture in grammar shift remap; do
    python -m slate.study --fixture "$fixture" --rates .024 .04 .048 \
      --arms $arms --seeds 101 131 151 181 211
  done
  python -m slate.study --fixture longRemap --updates 900 --rates .04 \
    --arms $arms --seeds 101 131 151 181 211
done
```

## 8. Executed projection work and training ledger

| arm | tiny params | tiny FLOPs/ID | proxy params | proxy MF/ID at 2,048 |
|---|---:|---:|---:|---:|
| register | 17,194 | 112,840 | 46,511,026 | 280.806 |
| fixed | 17,137 | 112,300 | 46,511,169 | 280.746 |
| pulseBlocks | 17,106 | 86,568 | 46,424,626 | 109.367 CPU; ≤112.022 tiled |
| rootLock | 17,098 | 111,372 | 46,467,634 | 280.352 |

Projection FLOPs count actual matrix shapes, two per MAC, including
forward, input gradient and weight gradient. For `R` executed rows
summed over layers, width `d` and active lanes `a`, this is
`2 × 3 × (3da + ad) × R`. Tiny CPU executes 7,680 projection FLOPs/ID
for PulseBlocks and 30,720 for RootLock. On the proxy these are 56.623
and 226.492 MF/ID before padding. All totals retain `packCost` estimates
for the common head, routing and pointwise work, not hardware counters
or optimizer, sort, memory traffic or wall costs.

The proxy Triton kernels round each route's count up to 32 separately
for forward and dX row tiles and dW reduction tiles. Feature dimensions
divide the tiles. At 2,048 IDs the maximum is 2,144 rows/layer, not
2,048: e.g. 1/1/1/2,045. The bound is 3.85× less arithmetic than
Transformer's 430.886 MF/ID, not a speedup to equal BPB. Training records
`totalProjectionRows` and `totalProjectionFlops`; the multiplier uses
actual counts for `totalFlops` and crossings, not `plannedFlops`.

CPU proxy diagnostic: seed 17, IDs 0…2047 split 1024+1024, target-only
NLL backward, all gradients finite. PulseBlocks executed 12,288 rows.
Rounding those same observed route counts for Triton would give 12,640
rows, 58.245 projection and 110.989 total MF/ID. This is a replay of CPU
routes, not observed L4 routing or throughput.

## 9. Verification and L4 handoff

| check | result |
|---|---|
| `python -m unittest discover -s tests` | 88 run, 84 passed, 4 skipped |
| `python -m unittest discover -s prototype` | 7 passed |
| `python -m slate.proxyCheck` | passed; initial NLL 9.84334 pulseBlocks, 9.81942 rootLock |
| CPU mechanism checks | selected projection adjoints, inactive gradients, serial RootLock STE, no-write distractions, refractory carry and reset passed |
| CPU `--preset fast` | both arms, tiny whole-pack endpoints and projection ledgers passed |
| L4 FP32/BF16 and throughput | preflight implemented, not run; ≥45K IDs/s (60K stretch) unverified |

On an approved prepared L4 only, in the README environment with NumPy,
from the checkout root using a fresh directory:

```bash
timeout -k 30s 60m python3 -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformer bandImprint \
  --arms pulseBlocks rootLock register fixed \
  --evalPacks 32 --discardWeights --seconds 3510 \
  --out runs/slate-v4/r6-fast
```

The run gates data preparation on CPU-vs-Triton FP32/BF16 output and
gradient checks, including root carry, partial tiles, empty routes and
packed planes. Require `triton: true` in `preflight.json`. Inspect
`summary.json` for `trainTps`, held BPB and actual crossings. The fast
preset tunes at 500K on seed 17 and freezes those recipes for seed 101
at 500K, 2M and 6M. This is a diagnostic, not paired GPU confirmation.
