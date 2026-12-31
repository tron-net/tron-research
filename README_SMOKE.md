# Slate v4: matched-compute screen

[Design and derivation](proposal_v4.md) · [CPU measurements](V4_RESULTS.md) ·
[Round 2 experiments](V4_ROUND2.md) · [Round 3 registers](V4_ROUND3.md) ·
[Round 4 tests and L4 interpretation](V4_ROUND4.md) ·
[Round 5 persistent slots](V4_ROUND5.md) ·
[Round 6 routed projections and signed roots](V4_ROUND6.md) ·
[Round 7 attribution and confirmation](V4_ROUND7.md) ·
[Round 8 recall and timing](V4_ROUND8.md) ·
[Requirements for a win](SLATE_GATES.md). Round 8 has CPU results only.
The older v3 runner and checkpoint schema remain
available below; use **`--v4` as the first argument** to select this screen.

## Prepared L4 only, after approval

Use one prepared `g6.xlarge`, one visible NVIDIA L4, GNU `timeout`, Python
3.12 and the GPU environment described under v3 Setup (PyTorch 2.6, Triton,
datasets 3.6). Allow ≥16 GiB free for this run plus OS and dataset caches.
Stage only `slate/`, `prototype/flux.py` and `smoke_test.sh`, retaining the
layout. No provisioning, shutdown, uploading or pretrained weights. From the
checkout root on that host:

```bash
./smoke_test.sh --v4 --out runs/slate-v4/l4-01
```

### Round 8 — approved, prepared L4 only

Keep queued R7 experiments on their original revision for consistent timing.
For R8 require `preflight.json` with `triton: true` and `pulseClasp` in
`round8`. Use NumPy and fresh directories as in R7. Repeat identical
arguments to resume. See [Round 8](V4_ROUND8.md) for profiling and confirmation.

```bash
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformer transformerLiteral bandImprint \
  --arms fixed register pulseBlocks pulseFixed pulseClasp \
  --evalPacks 32 --discardWeights --seconds 3480 --out runs/slate-v4/r8-fast
```

### Round 7 — approved, prepared L4 only

Use the environment above with NumPy and fresh output directories. Run
one command per approved slice. Repeat **identical** arguments to resume;
the timeouts below are limits, not completion estimates. Allow ≥20 GiB
free plus caches. Do not reuse pre-R7 manifests.

```bash
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformer transformerLiteral bandImprint full \
  --arms fixed fixedNoTape ce ceNoTape pulseBlocks pulseFixed pulseResonance pulseResonantFixed \
  --evalPacks 32 --discardWeights --seconds 3480 --out runs/slate-v4/r7-fast
```

Require `triton: true` and `round7` in `preflight.json`. The default grid
is .0003/.001/.003/.006/.01 for everyone, plus up to two edge probes.
Fast freezes 500K dev recipes for seed 101. Check `recipes` for boundaries
before interpreting results. For **attribution only**, run single-term
knockouts at the same dev-selected fixed LR (the control below is also
forced to that LR; do not use these crossings for a speed claim):

```bash
fixedRate=$(python3 -c 'import json; print(json.load(open("runs/slate-v4/r7-fast/summary.json"))["recipes"]["fixed-500000"]["rate"])')
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformerLiteral --rates "$fixedRate" \
  --arms fixed ce fixedNoTape ceNoTape fixedNoNext fixedNoAhead fixedNoBalance fixedNoBudget \
  --evalPacks 32 --discardWeights --seconds 3480 --out runs/slate-v4/r7-terms
```

After screening, freeze one winner **before** opening confirmation.
Example below uses `pulseFixed`; substitute the selected name once.
Expect multiple slices: at least 912M nominal training IDs for four
models, excluding edge probes. This retunes each horizon on dev, stops
on a boundary and uses seeds 131/151/181 and test packs 65–128.

```bash
winner=pulseFixed
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --preset confirm --rung 3 --controls transformer transformerLiteral bandImprint \
  --arms "$winner" --evalPacks 64 --discardWeights --seconds 3480 \
  --out "runs/slate-v4/r7-confirm-${winner}"
```

Inspect `summary.json` → `rows` (BPB, tape offers/correct, actual
projection work, `trainTps`), `comparisons` and `paired`. Require 3/3
joint hits at the 20M reference against each control. See the Round 7
report for limitations. Earlier commands below are historical.

### Round 6 — prepared, approved L4 only

Use a fresh directory in the activated environment above, with NumPy installed.
The CPU study did not establish an equal-quality win. This is a diagnostic,
not a confirmation run. Allow ≥20 GiB plus caches. Run from the checkout root:

```bash
timeout -k 30s 60m python3 -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformer bandImprint \
  --arms pulseBlocks rootLock register fixed \
  --evalPacks 32 --discardWeights --seconds 3510 \
  --out runs/slate-v4/r6-fast
```

The watchdog is a limit, not a runtime estimate. Preflight must report
`triton: true` and both Round 6 arms before training. In `summary.json`
inspect `rows` → `trainTps`, held BPB, `totalProjectionRows`,
`totalProjectionFlops` and `flopsPerToken` for the new arms. PulseBlocks
targets ≥45K IDs/s (60K stretch). Its projection count includes forward,
dX and dW and rounds each nonempty route to 32 rows independently.
The remainder is modeled arithmetic; `plannedFlops` is a ceiling, not
the value used for crossings. Check `comparisons` for observed hits.

### Round 5 — approved L4 only, fresh directories

Use the activated GPU environment directly on the prepared host above.
Allow ≥20 GiB free plus caches with `--discardWeights`. Start with
**one** candidate. The fast diagnostic uses seed 17 dev at 500K to
choose each arm's LR (.0003/.001/.003, matrix WD .1), then trains seed
101 from scratch at 500K, 2M and 6M with those frozen recipes. The
controls are the RoPE/SwiGLU Transformer and the banded imprint control.

```bash
timeout -k 30s 25m python3 -u -m slate.multiplier \
  --preset fast --rung 3 --controls transformer bandImprint --arms duetPrior --rates .0003 .001 .003 \
  --evalPacks 32 --discardWeights --seconds 1410 \
  --out runs/slate-v4/r5-fast
```

18 fits, ≤30M training IDs. At 30K IDs/s training alone takes 16m40s;
20–25 minutes requires fast cached input, JIT, evaluation and checkpoint
writes. Not a measured runtime. Even 20K/s leaves no overhead. The
watchdog may interrupt; resume only with approval and identical arguments.
Check `preflight.json` before accepting metrics: missing L4/BF16/Triton,
silent fallback or failed FP32/BF16 output, carry or gradient parity aborts
the run. Inspect `summary.json` → `rows` for actual IDs, `trainTps`
(target ≥35K), `peakDeviceMiB` and held BPB. Inspect `recipes` for LR
boundaries; expand those grids in a new directory. The 500K recipe may
not transfer. `comparisons` needs an observed hit against **each** control;
a 2–3× trajectory merits further testing, not a claim. Ratios use actual
whole packs, not the nominal 6M/2M ratio.

**Separately approved confirmation**: restore independent LR × WD tuning
at every endpoint, then three paired test seeds. Start with rung 3 only.
Repeat the same command for approved one-hour slices until complete;
only then consider `rung=1` and `rung=2` in their own directories.

```bash
rung=3
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --rung "$rung" --controls transformer bandImprint --arms duetPrior \
  --tokens 500000 1000000 2000000 4000000 8000000 10000000 \
  --rates .0003 .001 .003 --decays 0 .1 --seeds 101 131 151 \
  --evalPacks 128 --discardWeights --seconds 3420 \
  --out "runs/slate-v4/r5-confirm-${rung}"
```

162 fits / ≤688.5M training IDs per rung (~6h23m training at 30K/s).
See Round 4 below for resume, disk and RAM caveats. Require `paired`
jointThreeX 3/3 at 10M against both controls at **every** rung, then
refine brackets and apply [the qualification gates](SLATE_GATES.md).

### Round 4 — new directories only, approved L4 only

First rerun the loss/edge controls, then screen the compact planes. Each
command includes Transformer and Mamba-style; allow ≥20 GiB free per run
plus caches. Check `preflight.jsonl`, including dispatch and adjoints of
the strictly-past bank kernel (FP32 and BF16). Reject fallback, NaNs,
memory pressure or LR boundaries; do not compare mixed code revisions.

```bash
./smoke_test.sh --v4 --arms default fixed isolated register registerAdaptive registerFixed registerSelf --rates .0003 .001 .003 --out runs/slate-v4/r4-loss
./smoke_test.sh --v4 --arms bandImprint register latch bankPlain bankBare bankNorm bankFade --rates .0003 .001 .003 --out runs/slate-v4/r4-banks
```

For a **separately approved long run** use the same activated Python
environment directly, not the 29-minute smoke wrapper. First execute rung
3 (~46M); only repeat for 1 and 2 (~21M and ~34M) if justified. This is
a depth ladder, not the full qualification suite. Example resumable
one-hour slices, external watchdog required:

```bash
rung=3
timeout -k 60s 60m python3 -u -m slate.multiplier \
  --rung "$rung" --controls transformer bandImprint --arms bankBare registerFixed \
  --tokens 500000 1000000 2000000 4000000 8000000 10000000 \
  --rates .0003 .001 .003 --decays 0 .1 --seeds 101 131 151 \
  --evalPacks 128 --discardWeights --seconds 3420 \
  --out "runs/slate-v4/r4-multiplier-${rung}"
```

Budget before launch: **216 independent fits, up to 918M training IDs
per rung** (~8.5 h at 30K/s before evaluation, input, JIT and saves;
not a runtime guarantee). Allow ≥20 GiB free plus dataset caches with
`--discardWeights`, or ≥140 GiB per proxy run without. This flag removes
completed trial weights after metrics publication, retaining JSONL and
interrupted checkpoints. Allow RAM for up to ~20M packed IDs plus Python
objects. Preparation must finish within a slice; repeat the identical
command after a timeout. Keep a single writer. Watchdog includes startup;
never let a slice imply permission for further paid time.

`summary.json` → `recipes` (seed 17 dev BPB only per arm and budget;
expand boundary winners in a fresh run), `rows` (actual whole-pack costs),
`comparisons` (paired observed test crossings), `paired` (counts reaching
target and joint ≥3×). Require 3/3 against **both** controls at the
predeclared 10M endpoint on every rung, inspect earlier endpoints and
repeat with closer brackets before claiming a multiplier. Missing hits
are censored. Read [the protocol](V4_ROUND4.md) before interpreting ratios.

Round 3 leaves the default unchanged. For the register screen on an approved
prepared host (separate time and storage budgets, 21 checkpoints each):

```bash
./smoke_test.sh --v4 --arms full band bandImprint mambaImprint register --rates .0003 .001 .003 --out runs/slate-v4/r3-l4-controls
./smoke_test.sh --v4 --arms broadPhase register registerSelf registerPlain registerNoTape --rates .0003 .001 .003 --out runs/slate-v4/r3-l4-register
```

Require preflight parity including strided register clocks and fused reads
with and without a delay bypass. The tiny runs do not validate GPU dispatch.

Round 2 **alternative** commands
on the approved prepared host, each with a separate time/storage budget:

```bash
./smoke_test.sh --v4 --arms full band ce phase phaseImprint --rates .0003 .001 .003 --out runs/slate-v4/r2-l4-core
./smoke_test.sh --v4 --arms bandImprint mambaImprint imprint imprintSelf imprintNoTape --rates .0003 .001 .003 --out runs/slate-v4/r2-l4-copy
```

Both include the original transformer and Mamba-style automatically. Allow
space for 21 checkpoints per command; do not assume either finishes in
29 minutes. Compare across outputs only after verifying identical inputs,
budgets and control results. Re-run with expanded rates in a new directory
if a minimum is on a boundary. Do not transfer the tiny LRs to the proxy.

Each command includes preflight. It rejects missing BF16, Triton or L4,
checks strided active blocks, overlapping edges, clock and scan forward and
adjoints, compares BF16 training to reference, checks prefix/document
isolation, overlapping band gradients, delay kernels and proxy readouts
on shifted independent full-vocabulary IDs (excluding BOS) before opening
FineWeb-Edu. A mismatch aborts. The result goes to `preflight.jsonl`. Do
not disable failures or treat a partial summary as a comparison.

Default: `--protocol flops --steps 64 --arms default ce fixed --rates .0003
.001 .003 --seed 17`. Transformer and Mamba-style are always included; each
of the five arms trains from scratch for **each** LR. All use the learned
readout, packed target-only scoring, AdamW, 3% warmup, cosine decay, clip 1,
FP32 master weights and reductions, CUDA BF16 autocast, no `torch.compile`
or replay, one complete pack per update. Choose each arm's LR by `dev.bpb`,
never `heldOut.bpb`. The test of an optimum at the edge needs an expanded
sweep before qualification.

The **entire invocation** has a 29-minute TERM watchdog with 50 seconds
before KILL. `--seconds` (default and max 1,680) is an earlier cooperative
deadline checked before each run and optimizer update. Use the wrapper: the
Python module alone has no hard watchdog. The cap is not a guarantee of
completion or an instance billing limit. Estimate, not an L4 result: at
~3M training IDs, 5k aggregate IDs/s means ~10 min training. Reserve 3 min
preflight/JIT, 5 input, 6 checkpoints, 2 evaluation and 2 slack. Provisioning
is outside the command. Slow storage, networking or kernels may time out.
Every extra command below is a **separately budgeted run**, not part of the
first 30 minutes.

```bash
# Alternative field dynamics, one LR, same arithmetic budget
./smoke_test.sh --v4 --arms transport dual event eventCe isolated --rates .001 --out runs/slate-v4/l4-fields
# Equal updates / identical tokens, NOT equal FLOPs
./smoke_test.sh --v4 --protocol steps --steps 64 --rates .001 --arms default ce v3 --out runs/slate-v4/l4-tokens
```

## Offline verification

Use the existing CPU `.venv` and fresh output directories. `--tiny` uses
only the generated grammar; it never requests a dataset.

```bash
.venv/bin/python -m unittest discover -s prototype -v
.venv/bin/python -m unittest discover -s tests -v
./smoke_test.sh --v4 --tiny --out runs/slate-v4/offline-01
./smoke_test.sh --v4 --tiny --protocol steps --steps 64 --rates .003 --arms default ce v3 transport dual threshold --out runs/slate-v4/sanity-01
```

## Comparison contract and files

`slate/screen.py` deduplicates raw documents by SHA-256. First digest byte
mod 10 assigns 0 to dev, 1 to test and the rest to training. ByteRent fits
only on complete training documents no longer in bytes than the pack cap,
through at least 65,536 bytes (tiny 1,024). No pretrained tokenizer.
GPU source is the pinned FineWeb-Edu stream below. Each split is packed
separately, dropping records over 2,048 IDs (tiny 128), never truncating.
No labels cross BOS. Every arm consumes prefixes of one cached training
order and the exact same 8 dev and 8 test packs (tiny 4 each). BPB is
total negative target log probability divided by `ln(2) × total original
target bytes`, never a mean of pack ratios and never including auxiliaries.
Hash deduplication does not remove near duplicates.

`slate/experiments.py:packCost` estimates **training** arithmetic per actual
pack. Count multiply-adds as two, charge three times forward plus separate
router-loss work. For length T and width D, include the tied vocabulary and
learned readout, `2D(V+D)+5V` per ID forward. The packed transformer pays
`4DT` per layer for both dense masked products plus projections, SwiGLU,
normalization and softmax allowances; this prices the actual full-square
mask implementation, not ideal window sparsity. Charge the selective SSM
for all projections, four-tap convolution and four diagonal states per lane.
V4 pays `2(4DH+2D·rank)` per plane plus all scan lanes, gates and k padded
source blocks, even below threshold. Raw loss logs add `22N`, active local
derivatives `12N` each; the adjoint is reused. V3 includes padded panels.
These are **estimates**, excluding optimizer, integer routing/lookup, data
movement, validation and setup. Report wall throughput too. Recalibrate
against device traces before a quality claim.

`--protocol flops` takes `--steps` (≥64) times the largest full-pack cost
in the whole grid as a common ceiling, independent of selected arms. Each
trial uses the longest whole-pack prefix below it; abort below 98% or if
actual accumulated ledger and plan differ. Thus matched cost need not mean
equal tokens. Total parameter spread must be ≤2%. `--protocol steps` uses
exactly the named number of identical packs instead. Neither is equal time.
Round 2 adds the padded band and impulse costs described in
[the CPU study](V4_ROUND2.md). Use fresh directories; the maximum proxy
pack cost and the v4 configuration schema have changed.

`input.json`, `tokenizer.json`, `packs.pt` pin the input and configuration.
`summary.json` is updated atomically after each trial. `rows` contains
`params`, `trainFlops`, `flopsPerToken`, `totalTokens`, `totalBytes`,
`trainTps` (including optimizer, excluding evaluation and checkpoint I/O),
`peakDeviceMiB` (peak training allocation; null on CPU), `dev`, `heldOut`
and tiny v4 parameter-gradient audits. `selected` maps each arm to its
lowest-dev-BPB row. Each `<arm>-<rate>/` holds its own checkpoint, dictionary
and append-only update JSONL with LM loss, BPB, gradient norm, LR, cost,
timing, memory and all applicable field diagnostics. `routing` is actual
activation frequency per site; `pulse` and `strength` average over k slots
including zeros. For each enabled term inspect `Norm`, `Cos`, `Conflict`,
`Weight` and `Weighted` alongside its raw value.

Resume with the identical command on the same private volume. Completed
rows skip; interrupted trials recover optimizer, scheduler, RNG, metrics and
cursor from the latest atomic checkpoint. Step zero, every 32 updates or
30 min, completion, catchable crash and pause use the v3 boundary protocol
below. For pause send USR1 to the **Python worker**. During optimizer mutation
or hard kill the previous durable checkpoint wins; take the latest log entry
per step. Preflight and incomplete input preparation restart. Never reuse
another run's output or load untrusted checkpoints.

## Runnable ablation grid

Pass any names after `--arms` with a new `--out` (use `--tiny` offline).
The complete named configs are `slate.experiments.grid("proxy")` and
`grid("tiny")`. Split runs by column of interest; keep seed, protocol and
rates fixed. `--arms` replaces the v4 subset, not the controls.

| Axis | Names and changes from `default` |
|---|---|
| Reference | `default`: diffuse, top 8 of 4×8, adaptive, copy on; `v3`: original corrected Slate |
| Objective | `ce`, `fixed`, `predict` (next + ahead), `noNext`, `noAhead`, `noBalance`, `noBudget` |
| Activation | `threshold` (>0.25), `strict` (>0.8), both capped at k; `sparse`, `wide`, `dense` (4, 16, 32 sites) |
| Geometry | `square` (4×4, k=4), `largeGrid` (8×8, k=16), `isolated` (self only) |
| Dynamics | `transport`, `dual`, `event`, `eventCe`, `dualThreshold`, `signedSparse`, `noCopy` |
| Transformer controls | `full` (whole pack), `local` (dense short mask), `band` (same short mask, tiled K/V) |
| Delay line, CE | `delay`, `relay`, `relaySelf`, `relayNoCopy`, `phase`, `phaseSelf` |
| Conditional shortlist loss | `recent`, `delayRecent`, `relayRecent` |
| ID filter, CE | `uniform`, `rhythm`, `imprint`, `imprintSelf`, `imprintNoTape`, `imprintDelay`, `phaseImprint` |
| Same filter on controls | `localImprint`, `bandImprint`, `mambaImprint` |

Tiny uses 2×2, k=2, with a 4×4 square and 2×4 alternate rectangle. The
legacy CLI remains unchanged when `--v4` is omitted.

---

# Slate v3: calibrated, packed smoke test

**After approval, on one prepared g6.xlarge Spot L4**, from the checkout root:

```bash
.venv/bin/python -c 'import torch, triton; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(), torch.__version__, triton.__version__)'
.venv/bin/python -m unittest discover -s tests -p 'testKernels.py' -v
.venv/bin/python -m unittest discover -s tests -p 'testPacking.py' -v
timeout -k 60s 27m ./smoke_test.sh --out runs/slate-fixed/l4-01
```

Run the GPU tests before timing; a failed test is a stop, not a performance
result. The timeout is a backstop, not a guarantee of completion or a billing
cap. Use a fresh `--out` for every new experiment. Do **not** point this
version at historical run directories. For a resumed run use the identical
command and surviving filesystem. The runner never provisions or shuts down
instances, changes AWS resources or downloads weights. The GPU default streams
training text; never use it on the dev server.

**Offline CPU:** `./smoke_test.sh --tiny` uses inline data. The
[diagnosis](DIAGNOSIS.md) includes the original failure, exact loss breakdown
and limitations. The v3 proposal describes the original baseline; the
readout, loss weighting and training schedule here supersede it.

## Setup

Use Linux, Python 3.12, one visible L4 with a compatible NVIDIA driver, and an already available persistent writable volume. Allow at least 10 GiB free for outputs, temporary checkpoints and cache **in addition** to Python, CUDA and OS storage. Do not rely on instance-store NVMe surviving termination. Stage only `slate/`, `prototype/flux.py`, `tests/testKernels.py`, `tests/testPacking.py` and `smoke_test.sh` in their original layout; no manuscripts, hidden checkout files, logs or development environments. Keep the working directory and outputs private. Check source permissions and data handling rules before launch.

Example environment on the future GPU host (no installation by the runner):

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install 'numpy<2.3' datasets==3.6.0
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()'
```

Alternatively use a compatible preinstalled GPU PyTorch with `datasets` and set `PYTHON` to its interpreter. `PYTHON` overrides `.venv/bin/python`, then the fallback is `python3`. For local tests use a **separate CPU environment**, no dataset package needed:

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install 'numpy<2.3'
.venv/bin/python -m unittest discover -s prototype -v
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m slate.ledger
.venv/bin/python -m slate.diagnose
.venv/bin/python -m slate.benchmark --tokens 128 --steps 15 --warmup 3
./smoke_test.sh --tiny
```

## Defaults and interpretation

| | GPU screen | `--tiny` |
|---|---|---|
| source | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), sample-10BT, train, unshuffled streaming | two repeating inline UTF-8 documents |
| tokenizer | first 65,536 training bytes, 16,384 IDs | 512 bytes, 320 IDs |
| optimizer | 32 updates × 2 packs × up to 2,048 targets | 4 × 2 streaming tiles × up to 32 |
| distances in intervening IDs | 128, 2,048, 16,384, 262,144 | 16, 96 |
| trials | 1 per task per gap | 1 |
| directory | `runs/slate-fixed/proxy/` | `runs/slate-fixed/tiny/` |

Seed 17, same tokenizer and ordered input for all arms. The first tokenizer bytes are **training** data. Revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` is pinned in `slate/data.py`; ensure outbound Hugging Face access on the approved host. Streaming may read/cache larger parquet ranges than the sample size. No shuffled workers or background prefetch pool. The tokenizer fits fixed one-bit rent with exact counts on this small sample. No held-out tokenizer selection or pretrained components.

Before data access the actual Slate configuration scores 64 generated CPU targets.
Nonfinite LM NLL or deviation from ln(V) greater than 0.25 nats aborts the run.
The benchmark runs after dictionary fitting, before matched training.

GPU packs contain whole documents only. A record over the pack budget is
dropped, never shortened. Each document contributes one BOS input, no BOS
label and no cross-document target. One flat pass resets clocks and scopes
literal/semantic addresses, summary endpoints, paired labels, continuation
anchors, attention masks, recurrent states and convolution taps by document.
Balance statistics pool the pack; they need not match averaging independent
per-document penalties. Packed training needs no persistent tables or carry.
`--no-packed` restores streaming tiles and detached state; use this for long
documents, not to compare identical record sets. Probes always stream with
tiles of at most 512 IDs and no parameter adaptation.

131,072 targets per GPU arm is a ceiling. Every eighth update replaces the
last microbatch with the previous update's first fresh one if accumulating.
CPU uses FP32, CUDA BF16 autocast with FP32 weights, scans and reductions;
semantic records round to FP16. All three arms use the learned D×D readout,
the same optimizer, target-only training scores and data schedule.

1. **Slate**, 45,761,602 parameters (tiny 17,350): grouped reciprocal settlement, span continuation and semantic consolidation. 180.346 MiB live proxy stream state. No attention.
2. **Transformer**, 46,019,072 (tiny 17,376): pre-RMS RoPE, 12 layers, 8 heads, SwiGLU 1,344. SDPA, sliding 1,024-ID per-layer window (tiny 32), carried K/V. Not full 256K attention.
3. **Mamba-style**, 45,730,848 (tiny 17,128): 17 blocks, inner 1,056, causal width-4 convolution, input-dependent step and B/C vectors, four real diagonal states per channel, skip and output gate. Shares the accelerated affine scan. Not an official Mamba implementation.

Only total parameters (within 2%) and input schedule are matched. No equal-FLOP, equal-time, convergence or quality claim. `summary.json` compares:

* `metrics.trainBpb`: cumulative canonical training bits per original byte, excluding auxiliary losses, including replay. `loss` (nats/ID), `bpb`, `tokensPerSecond` and gradient norm refer to the last update. `trainTps` is total scored IDs / summed update seconds including input and optimizer but excluding checkpoint writes, model setup and probes. `trainSecondsThisInvocation` includes initialization, recovery and saves, **not** time on a lost instance.
* `peakDeviceMiB` is training peak allocated CUDA memory, not reserved memory or total device use. `peakHostMiB` is process high-water RSS on Linux. `stateNorm` is the Slate trace norm or control carry norm. Slate additionally reports per-plane routing fractions, final energy per node, literal hit rate, semantic occupancy-at-read versus accepted rate, correctness Brier score and next-route accuracy when available.
* `probes`: direct byte IDs (not canonical natural text), seeded distractors, gap after source and before query. `needle` repeats a 4-ID cue for one ID. `copy` requests 16 IDs free-running. `associative` changes delimiters around a 2-ID cue among competing key/value bindings. Each trial resets and streams the entire prefix, then feeds back **greedy predictions only**. `exact`, `tokenAccuracy`, first-answer `firstNll` in nats, and Slate-only `firstLiteral` (candidate matched the first target, before the mixture) are separate. A single trial checks execution, not retrieval quality.

## Timing and ablations

`benchmark.jsonl` appends synthetic measurements for a separate-document
eager reference, packed Slate, one sweep, both stores off, transformer and
selective SSM. All use four equal-length documents at the default token
count, two warmups, five timed AdamW steps (`--benchSteps`), no I/O in
the timed region. `stageMs` uses CUDA events or CPU wall time. Total rate
uses synchronized elapsed time; compilation and warmups are excluded.
The reference uses the corrected head and full log probabilities. The
one-sweep and store removals change the task computation, not just speed.
For an independent longer GPU benchmark without any dataset:

```bash
.venv/bin/python -m slate.benchmark --device cuda --size proxy --tokens 2048 --steps 20 --out l4-benchmark.jsonl
```

`--no-fastScan`, `--no-fastSettle`, `--no-fastMemory` individually restore
the PyTorch tree scan, eager GEMM epilogue and tensor span verification.
CUDA with Triton uses a tiled FP32 prefix scan and reverse adjoint, cuBLAS
panel products with fused settlement arithmetic and backward, and fused
anchor verification. CPU or absent Triton uses PyTorch automatically.
`--no-compile` disables dynamic `torch.compile` of the target scoring head;
`--no-targetOnly` restores full distributions. `--no-benchmark` skips timing.
Use `--sweeps 1`, `--no-semantic`, `--no-literal`, `--semanticWeight 0.1`,
`--auxScale 0` or `--readoutStd` for independent training interventions.
`python -m slate.diagnose` includes the historical direct decoder; it
deliberately fails the smoke calibration bound. Use separate output paths.

## Configuration, persistence and recovery

`./smoke_test.sh --help` lists overrides. `--local PATH` substitutes a binary file, one document per line including the newline, cycled deterministically. Supply enough distinct substrings for the chosen vocabulary. Example offline: `./smoke_test.sh --tiny --local ./sample.txt --out runs/slate/local --steps 10 --tile 16 --accumulate 2 --saveEvery 2`. Use only synthetic local data for dev checks. `--sampleBytes` bounds dictionary fitting; excessive values can exhaust host RAM. Do not increase tile size before measuring headroom.

For a **separately budgeted** 1M probe, reuse the same completed run with `--no-benchmark --distances 262144 1048576 --trials 2`. Previous summaries are archived. This is **not** in the estimate. The same streaming API accepts longer gaps without growing state; literal pointers expire near 2²¹ IDs.

`input.json` and `tokenizer.json` pin the input and learned dictionary. Each arm has `<name>.jsonl` (one record per update, also printed), `<name>.pt` (latest coherent checkpoint) and a row in `summary.json` published after probing. Slate uses `slate.jsonl`, `slate.pt` and the `slate` summary key. JSONL is append-only: after rollback use the latest entry per step and the checkpoint totals. A partial summary can contain fewer than three arms. Launch only one writer per output directory.

The trainer saves at step 0, every 16 updates or 30 minutes (first completed
update after the threshold), and on completion. It fsyncs, atomically replaces
and syncs the directory. Catchable failures outside an optimizer mutation
save a coherent boundary. During mutation or a hard kill the previous atomic
file is authoritative. During training send USR1 to pause, INT to interrupt
or TERM for shutdown: finish the current update, save and exit 128+signal.
The shell uses `exec`. Tokenizer fitting, microbenchmarks and interrupted
probes restart. A Spot notice is not a Unix signal: arrange for the approved
supervisor to forward TERM. No lifecycle automation is included.

**Resume:** on the surviving filesystem run exactly the same command and environment, with the same `--out`. Completed arms skip training but repeat probes. The checkpoint contains model, Adam moments, scheduler, tokenizer name and digest, input signature, step, stream cursor in fresh tiles, live state, replay sample, cumulative metrics, Python and PyTorch CPU/device RNG. Recovery replays tokenization from a pinned unshuffled source to the cursor, then restores RNG. Cost grows with consumed input. Keep source, package versions, code, paths and arguments fixed; changing the training budget changes the schedule and requires a fresh directory. GPU repeatability is not guaranteed bitwise. Only restore trusted files. Protect the whole output volume: raw token history is recoverable. Ignored by Git does not mean encrypted.

## Time budget and measured performance

**Estimate, prepared L4:** the old JSONL rates (2,651 / 9,401 / 3,414)
imply ~102 seconds for all three new upper-bound training budgets without
any speedup. One trial per cell is 842,112 gap IDs per arm, about 110
seconds combined at half the old two-trial elapsed times. Budget 3 minutes
for preflight, 4 for startup/stream/tokenizer, 6 for JIT and benchmarks,
4 for updates, 4 for probes, 4 for checkpoint I/O and 5 contingency.
This is planning arithmetic, not a measured rerun. Stop on nonfinite
results, <15% GPU headroom or an over-budget forecast. Use a separate
paid-time watchdog including setup and interruptions; verify shutdown
externally. Recheck Spot price and storage budget before approval.

**Measured CPU only**, PyTorch 2.6.0, FP32, one thread, generated IDs:

| Four documents, optimizer included | Reference IDs/s | Packed IDs/s | Ratio | One sweep IDs/s |
|---|---:|---:|---:|---:|
| Tiny, 4×32, 3 warmups + 15 measured | 1,802 | 5,256 | 2.92× | 7,138 |
| Proxy, 4×128, 1 warmup + 3 measured | 56.3 | 122.6 | 2.18× | 167.5 |

Reproduce proxy with `.venv/bin/python -m slate.benchmark --size proxy --tokens 512 --steps 3 --warmup 1 --cases reference slate oneSweep`.
Packed proxy averaged 1.19 s forward, 2.80 s backward, 0.18 s optimizer.
Host load varies; these are short runs. No CUDA measurements or validated
GPU speedup yet. Compare the new end-to-end `trainTps`, not warmed synthetic
throughput, with the old 2,651 IDs/s. 100× would require 265,100 IDs/s.
