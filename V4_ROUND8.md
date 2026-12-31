# Round 8 — where the time goes and what survives a distractor

**Decision:** screen `pulseClasp` alongside `pulseBlocks`, don't replace
`register` or promote a multiplier claim. The new latch cut long answer
BPB from 3.7227 to 2.4477 at ≤113.018 MF/ID proxy planning cost. The
five-seed result is on CPU synthetics, not FineWeb or an L4 speed test.

## 1. Arithmetic versus wall clock

**50K IDs/s was a target, not an L4 observation.** The supplied R6 update
has quality, not timings. At .003 (both on the boundary), pulseBlocks
at 2M scores 2.4381 versus Transformer's 2.4481 at 6M, a real endpoint
crossing for that screen. At 6M it scores 2.1100. Fixed's 2.1404 at 2M
is also promising. No matched-tape, interior-LR or three-seed conclusion
follows. Keep rootLock retired. No GPU, AWS, corpus or weights used here.

### Full 2,048-ID proxy pack, rung 3, training MF/ID

| charge | transformer | fixed | pulseBlocks | pulseFixed |
|---|---:|---:|---:|---:|
| QKVO + FFN or plane drive + output, no padding |224.133120|226.492416|56.623104|56.623104|
| additional rounded rows, maximum |0|0|2.654208|2.654208|
| attention pairs including softmax estimate |153.944064|–|–|–|
| router incl. selected gain |–|–|.087840|.087840|
| event dynamics incl. clock, scan and bridge |–|–|.345600|.345600|
| other core incl. lag, norms, residual and dense field dynamics |.658944|2.097792|.156672|.156672|
| tied vocabulary GEMM |50.331648|50.331648|50.331648|50.331648|
| readout GEMM + log softmax estimate |1.818624|1.818624|1.818624|1.818624|
| literal gate and mixture |–|.003108|.003108|.003108|
| imprint |–|–|.000744|.000744|
| auxiliary |–|.002240|0|.000280|
| **total ceiling** |430.886400|280.745828|112.021548|112.021828|

`transformerLiteral` adds .003108 to transformer. `register` totals
280.806092. The accounting convention is `slate.experiments.packCost`,
not an instruction counter. GEMMs count multiply and add separately,
forward, dX and dW. Attention bills the whole square despite masking.
Pointwise, scan, softmax and auxiliary costs are estimates. Embedding
gathers, integer work, tape search, optimizer and diagnostics aren't in
the ledger; omitted does **not** mean free.

* **Projection.** Per plane, `R = sum(32 ceil(count/32))` across four
  routes (zero for empty). Exact grouped dots cost `24 × 512 × 768 × R`;
  sum across six planes and divide by IDs. At 2,048, R is 2,048–2,144:
  4.69% projection overhead at worst, only 2.37% of total upper cost.
  At smaller lengths recompute; `totalProjectionRows` and
  `totalProjectionFlops` record actual grouped work. A 32×128 output
  program gathers rows; dW uses 64×64 tiles, reduces over each route,
  and writes even empty blocks. Forward/dX launch four full grids;
  only 64–67 of 256 row tiles per column tile do dots. Early exits
  save arithmetic, not scheduling. The 4-way weights still have to be
  cast and updated. Dense Transformer GEMMs have none of this routing.
* **Scan.** A 768-wide bus launches just 24 programs, each walking
  64 successive 32-row tiles, then again backwards. Fixed has 64
  programs per plane. Pulse keep/add/history alone occupy 18 MiB per
  plane in FP32. Small router reductions, FP32 clock, concatenations,
  bridge, and lag have dependencies and launch costs. The ledger's
  .346 MF does not bound their time.
* **Dictionary and tape.** An FP32 embedding lookup returns 4 MiB per
  pack before gradient accumulation. The common head is already 46.6%
  of pulse's upper cost. Log probabilities occupy 128 MiB FP32 per pack.
  Packed Literal sorts 6,144 writes and searches 6,144 queries, verifies
  three four-ID prefixes per row and tests continuations up to age 15.
  It doesn't scan a full streaming hash table each training step.
* **Optimizer and host.** At ~46M FP32 weights, fused AdamW still reads
  weight, gradient and two moments and writes weight and two moments:
  ~1.29 GB/update before clipping. At an assumed 300 GB/s this alone
  corresponds to ~4.3 ms of streaming traffic, not a measurement.
  Gradient norm, `hostMetrics`, scheduler, RNG bookkeeping and a final
  synchronization remain. None scale down fourfold with active width.

**Implemented:** v4 and controls now skip the discarded `base.max` and
winner comparison, saving a logical 128 MiB reduction read per tape
pack (~0.45 ms at 300 GB/s, ignoring caches and reduction cost). v3
and direct callers still get the winner by default. Both CUDA projections
reuse one stable order and five bounds per plane: six sorts, range
checks and searches removed per pack. No change to score, route,
normalization, objective or training schedule. No measured speedup yet.

### Timing budget, not fabricated kernel attribution

At the supplied R5 rates, transformer takes 59.71 ms/pack (34.3K)
and fixed 75.02 ms (27.3K). At the R7 pulse target (50K), 40.96 ms
versus 15.52 ms at equal effective FLOP/s leaves **25.44 ms to explain**,
not a measured stall. Effective rates would be 14.78 vs 5.60 TF/s
(2.64× difference; fixed ~7.66). Even deleting all padding cannot
explain this. A 3× throughput win requires ≤19.90 ms, ≥102.9K IDs/s,
or ~11.53 effective TF/s for pulse. Removing 50–75% of pulse projection
dots alone leaves ~82–68 MF/ID even before gate costs, not a further
2–4× overall win. A throughput win and time-to-quality differ.

Profile before selecting the next optimization. Compact the grouped grid
by prefix-summing tile counts and launching at most 67 row tiles, benchmark
packed contiguous GEMMs against gathers including both permutations,
and test a block-prefix scan with fused clock/read. Fuse target logsumexp
and its adjoint to avoid writing full FP32 log probabilities; preserve
the full vocabulary, literal log mixture and gradient. Benchmark clipping
and host synchronization separately. Require FP32/BF16 parity at each
change. These are proposals, not assumed savings.

On an **approved prepared L4 only**, `slate.profileStep` provides a
separate trace per arm (two repeated synthetic documents, five warmups,
three recorded steps, includes clipping and AdamW, excludes checkpoint,
LR scheduler and input preparation outside unpack). Use the shape-grouped
table and Chrome trace: attribute kernels via launch correlations, split
GEMMs by shape, include both adjoints and idle gaps, don't sum nested
inclusive totals. Recheck end-to-end `trainTps` without profiling; real
pack lengths, route skew and tape hits differ.

```bash
for arm in transformer transformerLiteral fixed pulseBlocks pulseFixed pulseClasp; do
  python3 -m slate.profileStep --arm "$arm" --trace "r8-${arm}.json" || break
done
```

## 2. What breaks longRemap?

The evidence points to **an interaction, not one switch**. `slate.recallProbe`
holds generated data, initialization of common weights, 900 updates,
.04 peak LR, clipping, AdamW and schedule fixed. Each row uses seeds
101/131/151, the same 128 held answers, and a one-plane pulse read/write
rule. Small deliberately unmatched-compute interventions, not contenders.

| active lanes | routing | delay | answer BPB by seed | mean |
|---:|---|---|---|---:|
|10|top-1|input|3.703, 3.716, 3.739|3.719|
|10|top-1 + fixed|input|3.722, 3.725, 3.737|3.728|
|10 per event|resonance|input|3.711, 3.730, 3.743|3.728|
|10|top-2|input|3.730, 3.696, 3.736|3.721|
|10|shared|input|3.725, 3.717, 3.724|3.722|
|10|top-1|clean|3.739, 3.718, 3.729|3.728|
|10|top-1|content|3.724, 3.715, 3.721|3.720|
|10|shared|content|3.728, 2.745, 3.708|3.394|
|40|top-1|input|3.644, 3.726, 3.712|3.694|
|40|shared|input|2.622, 3.361, 3.718|3.234|
|40|top-1|content|3.731, 3.716, 3.706|3.718|
|40|shared|content|2.002, 2.123, 2.392|2.173|

* **Routing:** retain the router's winning sigmoid in all probe cells.
  Shared always projects through block zero. Two fires two blocks,
  summing their drives and output projections separately with 1/√2
  scaling, still one ten-lane bus. Neither rescues the narrow input
  model. Shared vs top-1 on wide content improves all three pairs by
  1.55 bits on average. This controls the decision mechanism, not
  per-weight exposure: shared trains one coordinate system on every ID.
* **Width:** widen each block, retaining the original ten lanes and
  rescaling output initialization for fan-in. With top-1 this buys
  ≤.026 mean bits; with shared content it buys 1.22. This changes active
  capacity and parameter count. R7 resonance increased stored capacity
  but neither active width nor shared projection exposure; the 5/8
  own + 1/8 other reads still mix separately learned representations.
* **Delay:** always route from lagged input. Clean removes lag from
  value, gate and clock. Content adds an independently learned staggered
  delay of projected values only to the read, never to the write. With
  shared 40 lanes it improves all three over input by 1.06 bits on
  average. The 16 taps can't bridge the 24–48 distractors directly.
  Clean alone on narrow top-1 doesn't help. This intervention bundles
  removing clock contamination and providing read context; it does
  not isolate each derivative. Register also has spatial transmission,
  different gain and initialization. We have not explained its whole lead.
* **Supervision:** compare production `pulseFixed` and `pulseBlocks`
  under identical updates: +.009 mean bits, not a rescue. Mod-4
  supervision applies to the actual
  router, not the payload. It cannot explain a failure already present
  with CE. R7 shift 1.5345 → 1.7244 and short remap answer 3.2717 →
  3.5894 are consistent with competing routing objectives, not proof
  of gradient conflict. Don't infer that fixed's dense objective fails
  on text.

```bash
for seed in 101 131 151; do
  .venv/bin/python -m slate.recallProbe --seed "$seed"
done
```

## 3. pulseClasp: a two-contact, last-strike synapse

Instead of preserving a different fading trace for each route, give
the first plane a small set of shared physical lanes **upstream of
any lag or routing**. Each lane has two independently learned contacts
`a,b`, a signed payload `v`, and a release drive `r`, from one projection
of the current normalized dictionary row. Both contacts must be positive
to strike. A strike **replaces** the lane with `v sigmoid(a) sigmoid(b)`;
one silent contact freezes it exactly. Release `SiLU(r) × previous`
through a learned projection into the first plane's residual. A strike
cannot read itself. A silent BOS erases; a firing BOS starts a fresh
lane. Other planes inherit the residual, not another copy of the latch.

Packed execution is a batched prefix maximum over integer strike
positions followed by gather, with row zero for incoming state. No
token-pair scores, key search, attention window or learned decay in
the latch. The existing one-of-four pulse path keeps its grouped Triton
forward and adjoints. Only the last writer receives payload gradients
from subsequent reads; the contact sigmoids train on selected writes,
not through the discrete index. No STE, no labels, no claim of gradients
for missed strikes. Risks: dead contacts, overwriting by another cue,
BF16 sign changes near zero and a bandwidth-heavy integer prefix/gather.
This is a recall experiment, **not** dynamic projection skipping.

Tiny reallocates 40 routed lanes to 20 (5 active) plus 16 shared
five-matrix lanes: 17,106 parameters unchanged. Proxy keeps 6×768
active to preserve 128 alignment and adds 64 shared lanes only once:
46,588,466 parameters. An initial 128 shared lanes violated the global
2% parameter guard; reduced before final proxy validation. Tiny and
proxy allocate different fractions to recall, a substantial transfer risk.

**Accounting.** For T IDs, exact additional dense training dots cost
`30 × d × lanes × T` (4 input matrices + release, all three passes),
independent of strikes. Add `3 × (6d + 18 lanes) × T` for estimated
normalization/pointwise work; integer prefix and indexing are time
costs. `totalProjectionFlops` is grouped work only; `totalFlops` also
includes the clasp. Tiny 99,138 FLOPs/ID. Proxy +995,712 FLOPs/ID,
**110.363052–113.017260 MF/ID** at 2,048, ≥3.81× below transformer
on this ledger. The 120 ceiling is not guaranteed for short packs.

**L4 projection:** if pulse reaches 50K and the extra math runs at
the same effective rate, clasp takes ~41.32 ms/pack (49.56K IDs/s,
121 s/6M). Budgeting another 1–5 ms for the prefix, gather and launch
overhead gives ~48.4–44.2K (124–136 s/6M). Sensitivity scenarios,
not confidence intervals. At 44.2K vs 34.3K, ≥2.33× fewer IDs are
needed for joint 3×, ≥7.76× for 10× wall. Recompute independently
against measured transformerLiteral. No synthetic result proves that.

### Five-seed paired CPU yardstick

Seed 17 selects dev total BPB on .024/.04/.048. Grammar, shift and
short remap get ~1.41 GF of whole packs each; longRemap locks .04 and
900 updates (75,695 IDs), **not** equal FLOPs. 688/128 answer bytes.
Means over 101/131/151/181/211. Transformer controls select the bottom
rate on all short tasks; these are historical-grid comparisons, not
well-tuned baselines. Baseline fits started before the winner/order
optimization; the old CPU reference is unchanged mathematically.

| arm | grammar | shift | remap total / answer | longRemap total / answer |
|---|---:|---:|---:|---:|
| transformer |2.1386|1.7675|2.4685 / 2.8207|2.2665 / 4.1206|
| transformerLiteral |2.0963|1.6953|2.4172 / 2.6422|2.2369 / 3.9269|
| register |1.2818|1.1489|1.7535 / .1068|2.0665 / .8072|
| fixed |1.8116|1.4434|2.2281 / 1.9812|2.2090 / 3.4827|
| pulseBlocks |1.3704|1.5345|2.5615 / 3.2717|2.2107 / 3.7227|
| **pulseClasp** |1.3707|1.5397|2.1748 / 1.6916|2.1458 / 2.4477|

| arm | short LRs ×1000 | short updates | long answer bits in seed order |
|---|---|---|---|
| transformer |24/24/24|134/122/96|3.720, 4.710, 4.245, 4.199, 3.729|
| transformerLiteral |24/24/24|134/122/96|3.748, 3.717, 3.742, 4.666, 3.761|
| register |24/24/48|169/157/132|.034, 1.878, .033, .935, 1.156|
| fixed |48/24/24|170/158/133|3.717, 3.036, 3.710, 3.714, 3.237|
| pulseBlocks |40/24/24|221/206/178|3.703, 3.716, 3.739, 3.725, 3.732|
| pulseClasp |24/24/40|193/181/153|1.526, 3.314, 3.272, 2.010, 2.117|

Clasp improves both answer metrics in **5/5** pairs vs pulseBlocks,
including all long answers below uniform log₂12 ≈ 3.585. It loses
all five long pairs to register. Grammar essentially ties and shift
slips .0052. Don't promote it as a general replacement. A check on
shared clean writes is more justified than more private fading buses.

```bash
arms="transformer transformerLiteral register fixed pulseBlocks pulseClasp"
for fixture in grammar shift remap; do
  .venv/bin/python -m slate.study --fixture "$fixture" --rates .024 .04 .048 \
    --arms $arms --seeds 101 131 151 181 211
done
.venv/bin/python -m slate.study --fixture longRemap --updates 900 --rates .04 \
  --arms $arms --seeds 101 131 151 181 211
```

## 4. Compatibility, verification and L4 handoff

No R7 arm, preset, rate policy, checkpoint schema or manifest changed.
Keep queued experiments on a single revision so old and new timings
aren't blended. Use fresh directories for R8.

CPU PyTorch 2.6.0+cpu:

* `python -m unittest discover -s tests`: 98 run, 94 passed, 4 skipped
  after correcting the proxy parameter mismatch. `python -m unittest
  discover -s prototype`: 7 passed. `python -m slate.proxyCheck`:
  passed, pulseClasp initial NLL 9.78274, finite adjoints and target parity.
* Scalar latch vs batched prefix reads, carry and input/drive adjoints
  in FP32 and BF16; exact silent hold, packed resets, split streaming,
  prefix invariance, tape winner elision and cost checks. CPU preflight
  through multiplier; `slate.profileStep --tiny --arm pulseClasp` wrote
  a CPU trace. These **do not** verify CUDA or Triton.
* Tiny v4 wrapper default and 64-step fixed/pulseBlocks/pulseClasp
  passed. `--tiny --preset fast --tokens 256 512 --rates .01 --evalPacks 2`
  passed with the R7 fast list plus clasp, and separately the R7 terms
  list. Confirm on transformerLiteral vs clasp stopped correctly at
  a 256-ID dev boundary on the default grid. Fresh run with
  `--tiny --preset confirm --tokens 256 512 --rates .001 .01 .03 .06 .12 .24 .48
  --evalPacks 2` completed all three seeds. These tiny rates are not L4 advice.

On the approved prepared L4 described in `README_SMOKE.md`, require
`preflight.json` to report `triton: true`, `round7` and `round8` with
`pulseClasp`. The tiny full-model check uses reference grouped shapes;
separate aligned-width checks exercise the actual grouped Triton
forward/backward including partial and empty groups. Repeat unchanged
commands per approved one-hour slice.

```bash
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformer transformerLiteral bandImprint \
  --arms fixed register pulseBlocks pulseFixed pulseClasp \
  --evalPacks 32 --discardWeights --seconds 3480 --out runs/slate-v4/r8-fast
```

Only if the fresh curves and interior dev recipes justify confirmation:

```bash
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --preset confirm --rung 3 --controls transformer transformerLiteral bandImprint \
  --arms pulseClasp --evalPacks 64 --discardWeights --seconds 3480 \
  --out runs/slate-v4/r8-confirm-clasp
```

Inspect `recipes.boundary`, actual rows, `trainTps`, `totalSeconds` and
`totalFlops`. At each seed's 20M control BPB require an observed clasp
endpoint no worse on the same held split with **both** ratios ≥3 on
that same endpoint, for all three seeds against every control. No
interpolation, no substituting equal-ID arithmetic for time to quality.
