# What it would take to say Slate beats transformers

**Not established.** A short run can reject a recipe or expose a systems
problem. It cannot establish any of the following claims. Freeze code, corpus,
split hashes, data budgets, tests, thresholds and analysis before qualification.
Publish failures, drop counts, OOMs and timeouts alongside successes. A missing
result is not a pass.

## 1. Prediction at about 45M

* From scratch. Deduplicate across train, tuning and locked test at document
  and near-duplicate level. Use the same training-only ByteRent vocabulary,
  ordered packs, independent resets, loss masks, precision and evaluation set.
  Match total trainable parameters within 2%, counting tied storage once;
  report active parameters, optimizer work and all external state separately.
* Tune each model, including the transformer and selective SSM. Give each the
  same search FLOPs. At minimum try 0.3, 1 and 3 × 10⁻³ peak LR, expand if
  the optimum lands on the boundary, and tune warmup, clipping and width/depth.
  Include an optimized full-context causal RoPE/SwiGLU transformer and a
  windowed one; use the better validation result, not the weaker test opponent.
  A 1,024-window control alone does not support a general claim.
* Freeze the validation-selected recipe. Run ≥5 paired independent training
  seeds with matched data orders per pair and ≥100 MiB of locked, stratified
  held-out UTF-8. Measure `Σ next-ID NLL / (ln 2 × Σ target bytes)` excluding
  all auxiliary terms. Count all training forwards, backwards, recomputations,
  padding, auxiliary work and repeated examples. Calibrate the arithmetic
  ledger against kernel traces including skipped attention blocks, within 5%
  per arm, then match spend within 2% using whole packs. If accounting
  uncertainty reverses the conclusion, fail. Also compare equal training
  bytes and equal wall time, clearly labeled.
* Define paired improvement `d = (BPB_transformer − BPB_Slate)/BPB_transformer`.
  A noninferiority screen permits further work if the lower 95% confidence
  limit is ≥−0.5%. To claim a **win** require mean d ≥1%, mean d greater
  than its across-seed sample SD, positive d for ≥80% of pairs and a positive
  lower 95% paired confidence bound. Resample seed pairs then whole documents
  within domain, paired between models, ≥10,000 draws. No domain worse by
  >2% relative. Report both raw curves and uncertainty; never select by test.
  To attribute a win to the field or the objective, repeat the same paired
  test against isolated nodes or CE alone respectively.

## 2. Scaling, only after the first gate

Use 20M, 45M, 100M, 200M and 400M total parameters. At each rung run at
0.5×, 1× and 2× the training FLOPs of a reference transformer trained on
20 tokens per parameter, with its actual sequence lengths charged. Apply
the matching, tuning and seed protocol above. Stop before scaling past any
failed 1× noninferiority gate. Require wins at 45M, 200M and 400M at 1×,
noninferiority everywhere else, and no loss of the lead at 400M/2×.
Compare confidence bands of BPB vs training FLOPs, not extrapolated fits.

## 3. Usable context, not just stream length

At 2K, 8K, 32K, 64K, 128K and **262,144** context IDs, vary query distance
and source decile independently. Use ≥1,000 trials per task and ≥100
independent prefixes, no truncation, fresh state per example and free greedy
continuations. Report scores and prefix-clustered 95% intervals per length.
Require favorable confidence bounds at every length:

* ≥90% single-value recall, ≥60% exact 16-ID copies, ≥70% paraphrased binding,
  ≥85% latest-write answers, ≤5% false answers on missing keys and ≥60% each
  on two-hop tracing and aggregation. Inspect collisions, reordered edits and
  aliases. Worst decile ≥80% of mean; long scores ≥90% of short scores.
* Run the pinned official RULER suite (retrieval, tracing, aggregation, QA)
  with matched generator seeds, token budgets and decoding, extending lengths
  through 256K. Require macro ≥80/100, ≥90% of the 2K score and no category
  >2 points below the tuned long-context transformer. Report exact task
  versions, actual tokenized lengths and omissions; unsupported tasks fail.
* Require ≥1% lower natural long-document BPB than a last-8K reset and a
  measurable retrieval drop (≥5 points) when relevant historical values are
  shuffled. No cross-document leakage under prefix replacement, no corruption
  under chunking. Execution-only tests cannot substitute for these gates.

## 4. Transfer at 400M and above

Use contamination-screened, pinned versions of HellaSwag, PIQA, ARC-Easy,
ARC-Challenge, WinoGrande and LAMBADA. Lock prompts, scoring, normalization,
shot counts and few-shot examples before testing. Evaluate **non-thinking
first, then uncapped thinking** where supported, reporting results and all
generated tokens separately. Do not silently truncate a prompt or an answer.
Incomplete evaluations are failures. Require ≥1 percentage point macro gain,
positive paired lower 95% bound over seeds and examples and no task down
>2 points. A reasoning-only gain does not establish a base-model gain.

## 5. Throughput, memory and cost

Same accelerators, software, precision, batch constraints and quality target.
At each claimed size use ≥5 independent timed runs, ≥100 steady-state steps
after warmup and a separate end-to-end measurement including compilation,
data, optimizer and checkpointing. Report tokens/s, bytes/s, time to target
BPB, peak allocated and reserved device memory, host RSS, persistent bytes
per stream, prefill latency and decode p50/p95 at equal concurrency.

Require lower 95% bound on training tokens/s ratio ≥1, peak device memory
≤ control, no worse p95 decode, and ≥10% lower all-in cost to reach the
control BPB (accelerator time, CPU, storage, retries and amortized tuning at
the same prices). Require ≤4.8× median prefill time and ≤1 MiB incremental
live stream state from 64K to 256K at fixed tile size, discarding outputs.
Report cost per million generated IDs separately and require no regression.
If the control cannot fit, report its limit and retest on matched hardware
that can; an OOM alone is not a speed result.
