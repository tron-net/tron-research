# Round 9 — can Slate keep its early lead?

**The decision point is held-out BPB against plain transformer at 20M.**
On the supplied seed 101 L4 run, fixed led by 0.3253 at 6M but trailed
by 0.0553 at 20M. Fixed improved 0.1612 bits over the interval while
transformer improved 0.5418. In particular, the transformer's 20M
1.7297 beats even transformerLiteral's 1.8013. Keep plain transformer
in the comparison.

The 2.0150 vs 2.0828 train scores cannot diagnose overfitting.
`slate.train` divides cumulative training bits by cumulative bytes,
so early mistakes count even after the weights improve. The held-out
score uses endpoint weights. A direct overfit check would rescore an
already seen sample and matched unseen documents at the same checkpoint.
Neither saturation nor overfitting has been established.

## Two interventions

Both start with fixed's field dynamics, next/ahead/balance/budget
weights and literal tape. Each inserts one module after plane 4 of 9
(after 1 of 2 on tiny). That leaves five learned planes to transform
the correction before prediction. The backbone, readout and copy gate
initialize identically to fixed under the same seed. A learned per-lane
release starts at .05 to protect early behavior. This also risks a branch
that contributes too little. Both use the supplied summary of Tron.

### logicStack

Split the normalized residual into four simultaneous logic planes.
A shared linear encoder maps each plane to a 4×8 grid of four channels
per site (tiny 2×2 with two choices). Each site selects a hard symbol by
argmax after learned thresholds. Use a sigmoid straight-through derivative.
Add the one-hot pattern to the continuous drive to form anchors A.
An edge has conductance g = sigmoid(root + drive_i × drive_j), fixed
during the settle. Minimize per aligned lane

    E = sum_i (s_i - A_i)^2 + sum_neighbors g_ij (s_i - s_j)^2

by replacing each site's value with (A_i + sum g_ij s_j)/(1 + sum g_ij).
Start at A, update planes 0 and 2 together then 1 and 3 together, twice.
Each half-step minimizes a separable quadratic. Information can traverse
all three links in either direction. The shared decoder reads all four
planes. This is within-token computation. No future input participates.

The bet is that more examples refine recurring symbol combinations and
their interactions through shared weights even when the trace has run
out of room. Context changes the discrete decisions and edge strengths.
A hard bottleneck can also collapse to common codes or flip at BF16 ties.
The energy argument covers the inner sweep only.

### memColumns

Four parallel columns address their own memory by the sign bits of a
shared projection of four parts of the current normalized dictionary
row. Similar cues can reuse an address. Each has 256 slots at proxy,
eight on tiny. For each address retain the two latest occurrences.
An occurrence at j binds a projected contextual payload from **j+1**
as soon as that input arrives. At t read only owners j < t, so even
consecutive equal codes can at most read input t. A first visit releases
zero. The newest payload replaces the old one without decay. The second
payload measures drift, lane by lane.

    drift = abs(newest - older) if both exist else 0
    gate = sigmoid(root * normalized_context - softplus(sensitivity) * drift)
    contact = sigmoid(mean(abs(address_logits)))
    correction = release * read(contact * gate * newest)

The directed cue-to-successor connection changes within the document.
Inconsistent transitions weaken the corresponding lanes. Occupied
capacity grows with distinct codes up to the slot cap. Additional training
can improve the shared code projection, payloads and gates. Confidence
carries gradient to the projection, while discrete indices have no
derivative. Collisions or unstable assignments can erase useful bindings.
The intended advantage over a literal four-ID match is transfer between
related cues, including different surface prefixes.

Packed training stably sorts integer addresses including the document
number and gathers the preceding two owners per column. Streaming keeps
a compact table with one pending owner per column across chunks. Packed
work includes a sort and linear-size storage, with no token-pair matrix
or normalization across slots. Streaming compaction synchronizes to obtain
the table length. Neither arm adds a temporal window.

## Training ledger

Estimated MF per input ID at rung 3, full 2,048-ID pack, using
`slate.experiments.packCost`. Multiply-add counts twice, GEMMs include
both adjoints. Pointwise estimates use three times forward work.

| arm | parameters | backbone + head + loss | new projections | new pointwise | total |
|---|---:|---:|---:|---:|---:|
| transformer | 46,019,072 | 430.886400 | 0 | 0 | 430.886400 |
| fixed | 46,511,169 | 280.745828 | 0 | 0 | 280.745828 |
| logicStack | 46,545,345 | 280.745828 | .786432 | .061440 | 281.593700 |
| memColumns | 46,546,497 | 280.745828 | .811008 | .049536 | 281.606372 |

For width d = 512 and b = 8 bits, logic adds 3 × (d² + 40d)
for shared encode/decode, normalization, symbols, bonds, sweeps and release.
Columns add 3 × (d² + 2db + 32d + 16b) including the address projection,
two normalizations, drift, contact and gating. Fixed includes 226.492416
projection, 2.097792 other core, 52.150272 vocabulary/readout, .003108
literal and .002240 auxiliary. Transformer includes the full square
153.944064 pair charge. Real pack lengths matter. Both new totals are
about 65.35% of transformer here. Integer sorting, indexing, tape lookup,
optimizer and memory traffic still cost time outside this estimate.

## CPU yardstick

Mean held-out BPB over 101, 131, 151, 181 and 211. Seed 17 chooses
minimum dev total BPB on .024/.04/.048 for grammar, shift and remap
at about 1.41 GF per fit. The last two columns give those three rates
and update counts in order. LongRemap fixes .04 and 900 updates
(75,695 IDs, unequal compute). Short and long answer scores use
688 and 128 answer bytes respectively. Lower is better.

| arm | grammar | shift | remap total / answer | longRemap total / answer | LR ×1000 | updates |
|---|---:|---:|---:|---:|---|---|
| transformer | 2.1386 | 1.7675 | 2.4685 / 2.8207 | 2.2665 / 4.1206 | 24/24/24 | 134/122/96 |
| fixed | 1.8116 | 1.4434 | 2.2281 / 1.9812 | 2.2090 / 3.4827 | 48/24/24 | 170/158/133 |
| register | 1.2818 | 1.1489 | 1.7535 / 0.1068 | 2.0665 / 0.8072 | 24/24/48 | 169/157/132 |
| logicStack | 1.8501 | 1.4241 | 2.3809 / 2.5995 | 2.1850 / 3.1195 | 48/24/24 | 160/148/125 |
| memColumns | 1.6152 | 1.4262 | 2.3001 / 2.2448 | 2.1976 / 3.2531 | 24/24/24 | 160/148/125 |

| arm | remap answer BPB in seed order | longRemap answer BPB in seed order |
|---|---|---|
| transformer | 0.919, 3.585, 3.658, 3.573, 2.368 | 3.720, 4.710, 4.245, 4.199, 3.729 |
| fixed | 2.076, 2.498, 1.148, 1.893, 2.292 | 3.717, 3.036, 3.710, 3.714, 3.237 |
| register | 0.019, 0.055, 0.175, 0.164, 0.121 | 0.034, 1.878, 0.033, 0.935, 1.156 |
| logicStack | 3.503, 3.583, 1.468, 2.328, 2.116 | 2.741, 3.333, 2.654, 3.155, 3.714 |
| memColumns | 2.847, 3.022, 1.045, 2.165, 2.145 | 3.258, 3.129, 2.989, 3.179, 3.711 |

Both improve mean shift slightly and beat fixed on long answers in
3/5 pairs, but both regress on short remap. LogicStack loses all five
short answer pairs to fixed. An address tied to the current cue can
mix unrelated episodes at a repeated separator. The synthetic remap
requires retaining two arbitrary earlier labels through that separator.
Register wins every column of the mean table. No synthetic result
establishes a new text scaling curve.

Every selected short rate hit a grid edge. As a sensitivity check I
also locked grammar to .024 and 160 updates on the same five seeds
(add `--updates 160 --rates .024` in place of the rate grid). Fixed
scored 1.6006, logicStack 1.6007 and memColumns 1.6152. The apparent
memColumns grammar advantage is sensitive to the training recipe.
This additional comparison holds exposure constant and allows the
new arms about 6% more tiny arithmetic.

### Reproduce

```bash
arms="transformer fixed register logicStack memColumns"
for f in grammar shift remap; do
  .venv/bin/python -m slate.study --fixture "$f" --rates .024 .04 .048 \
    --arms $arms --seeds 101 131 151 181 211
done
.venv/bin/python -m slate.study --fixture longRemap --updates 900 --rates .04 \
  --arms $arms --seeds 101 131 151 181 211
```

I ran controls together and the new arms separately with the same
deterministic data and budget. CPU timings under concurrent load are
unsuitable for throughput comparisons.

### Verification

The test suite passed (103 run, four skipped), as did all seven prototype
tests. Parameter counts for the four L4 arms are within 2% at all three
proxy rungs. The launcher passed bash syntax validation.

CPU PyTorch 2.6.0. `slate.proxyCheck` passed, with initial NLL 9.69012
for logicStack and 9.68334 for memColumns, target parity and finite
gradients on all parameters. Multiplier preflight includes both arms
in FP32 and BF16. Tests cover suffix changes, document isolation, split
streams, carry after slot saturation, scalar owner/gradient parity,
reciprocal derivatives and decreasing inner energy. The CPU runs
exercise reference kernels only.

Both tiny smokes completed on generated data with
`--tiny --controls transformer --arms fixed logicStack memColumns --tokens 256 512 --evalPacks 2`
and separate fresh output directories. Fast used `--preset fast --rates .01`.
Confirm used `--preset confirm --rates .001 .01 .03 .06 .12 .24 .48 --discardWeights`
and completed seeds 131, 151 and 181. The wide grid is only for tiny.
Existing arms, defaults and the confirm boundary guard are unchanged.

## One prepared L4 g6.xlarge run

From the checkout root run `bash runs/slate-v4/l4_round9.sh`. Its exact
command is below. Use a fresh output directory for the first invocation
and repeat unchanged after interruption to resume.

```bash
/data/slate-work/.venv/bin/python -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformer --arms fixed logicStack memColumns \
  --tokens 6000000 20000000 --rates 0.0003 0.001 --decays 0.1 --seeds 101 131 \
  --evalPacks 64 --discardWeights --seconds 14100 --out runs/slate-v4/r9-l4
```

Fast selects on seed 17 dev at 6M and freezes each arm's LR for both
independent cosine endpoints. Both grid points are boundaries. This
screen could miss a change in the best rate by 20M. Confirm would stop
before testing on a two-point grid. No earlier held scores enter tuning.

Four arms × (two 6M dev trials + two seeds × 26M test training)
gives 24 fits, at most 256M training IDs. At prior L4 rates of
34K and 27.4K IDs/s for transformer and fixed and an assumed 20K
for each new arm, training takes about 2.95 h. At 16K each it takes
3.40 h. Allow time for preparation, preflight, evaluation and saves.
The 14,100 s soft deadline allows checkpointing. Throughput and the
four-hour fit are estimates, especially given the extra kernel launches.

Check `preflight.json` for Triton and round9, then `summary.json`
for both seeds, selected recipes, actual FLOPs and elapsed training time.
For each seed compare 6M BPB against fixed and 20M against **both**
fixed and transformer. A useful result keeps the early lead over
transformer, beats both at 20M, and costs fewer measured ledger FLOPs.
Report wall time separately. For a 50M sensitivity check let D be
arm BPB minus transformer BPB at each endpoint. Continuing the observed
gap change per log token gives D50 ≈ D20 + 0.761 × (D20 − D6).
A positive value warns of another crossover. Two points cannot validate
that extrapolation. No GPU, FineWeb or 50M result was generated here.
