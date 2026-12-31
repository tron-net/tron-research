# Round 12 — What can Tron remember, learn or do cheaply?

The most plausible use of the current architecture is keeping a small amount of changing information alive while a stream passes. Remembering a switch, binding a new value to a key, updating that binding, and generating its spelling are four different capabilities. Test them separately. The [architecture audit and five prioritized experiments](mindbench/theory12.md) are also included in the generated report.

This round uses stock R11 TronChat and the R11e transformer. The older tiled screen in `mindbench.round12` and `probe12` remains available for its existing tests. The discovery launcher never selects or trains those arms. The only new memory variant is labeled Hebbian throughout. The R11 model's inhibition coefficient is exposed for a reversible evaluation intervention with its original default and unchanged state dictionary.

## What the CPU pilot found

**A small Tron learned to keep a changing switch set through irrelevant events.** After training on 64 ticks, it generalized to 1,024. The strongest check gives two streams opposite initial settings followed by identical random non-events. All 64 pairs per seed required different final answers. Tron got both right on every pair. The control could only see the common suffix and got one answer per pair. This is a learned one-bit state with a real advantage over a fixed window. It is also a task other recurrent architectures could solve.

| Final prediction at 1,024 ticks | Tron, seeds 11 / 29 | Transformer, seeds 11 / 29 |
|---|---:|---:|
| Changing switch, constant background | 100.0% / 99.8% | 90.0% / 91.2% |
| Changing switch, noisy background | 100.0% / 100.0% | 87.7% / 91.0% |
| One event, common noisy suffix | 100.0% / 100.0% | 50.0% / 50.0% |
| One event, silence | 100.0% / 50.0% | 50.0% / 50.0% |

On the noisy twin streams, exchanging history at tick 16 flipped every Tron answer. Reset reduced single-answer accuracy to 50% on both seeds. Clearing only registers lowered it to 61.7% and 50%. Clearing only columns or only lag left it at 100%. The registers are the best lead for follow-up. The cuts measure what was necessary at one boundary. They cannot rule out help from the columns earlier or later.

**Retention has limits.** The separately trained quiet model kept both settings through 4,096 ticks on seed 11 but lost the distinction by 16,384. Seed 29 held both through 128 and lost the distinction by 256. That sweep exhausts the two possible quiet inputs per length. A stream with repeated switch changes often refreshes the answer. The difference between the noisy and quiet models also includes separate training, so attributing it to noise itself would require a controlled follow-up.

**Stock Tron failed at random binding. A learned successor matrix changed the result.** The following scores use four keys with random values and 512 new cases per seed and length. Guessing among the eight possible values averages 12.5%.

| Recall length | Stock Tron, 11 / 29 | Transformer, 11 / 29 | Modified Hebbian Tron, 11 / 29 |
|---|---:|---:|---:|
| 64 | 10.9% / 12.7% | 31.6% / 30.3% | 100% / 100% |
| 256 | 12.1% / 9.4% | 12.1% / 12.1% | 87.3% / 100% |
| 1,024 | 11.9% / 11.9% | 12.9% / 13.7% | 25.8% / 41.8% |

On a separate 64-tick twin test the modified model scored 100% for one-time bindings and 48.0% / 49.8% after the queried value was revised. A random choice between the two supplied values would average 50%. The model never trained on revisions, so the experiment cannot separate interference from lack of supervision. Next train both additive and error-correcting writes on identical streams with revisions and test untouched keys too. A successful symbol lookup still leaves multi-token chat recall open.

See the [per-seed CPU record](runs/slate-v4/discovery-cpu.json) for the full numbers. These exploratory experiments use synthetic symbols. The L4 language results and measured device costs are pending.

## One L4 run

From a prepared g6.xlarge with the tracked checkout at `/data/slate-work-r12`, run

```bash
cd /data/slate-work-r12 && bash runs/slate-v4/l4_round12.sh
```

Use a tracked checkout or an archive of HEAD. Keep the private source directory on the development machine. Include the tracked theory Markdown alongside the Python files. No paper, diagram, beta engine, old run directory or model file is needed in the checkout.

The launcher uses `/data/slate-work/.venv/bin/python`, bf16 CUDA, PyTorch, NumPy, Triton, tokenizers and datasets. HF_HOME is `/data/cache/huggingface`. Only the L4 opens the pinned FineWeb-Edu stream. The control and Tron use the same serialized 8,192-piece byte BPE with a separate end ID. All four weights come from `/data/slate-work/runs/slate-v4/tronchat-r11/`. The web pair is `web.pt` and `transformer-web-eqflops.pt`. The chat pair is `chat.pt` and `transformer-eqflops.pt`. The loader checks model type, shape, vocabulary and tokenizer identity. Historical training-stream equality is inherited from R11e, subject to its legacy hash limitations.

The run creates **/data/slate-work/runs/slate-v4/tronchat-r12/** exclusively. Existing output blocks a rerun. Allow several GB of free disk plus the data cache. Check `status.json` for the active stage, timings and final completion flag. Each probe atomically replaces its own JSON as results arrive. Training saves the latest weights, model configuration, class, step and applicable codec every 270–290 seconds at update boundaries and on completion. These are inference snapshots without optimizer state. The final report is `CAPABILITIES.md`. Between stages it is marked incomplete. A missing input, budget mismatch, nonfinite metric, failed probe or timeout exits nonzero. The shell prints the temporary log location on failure and moves the log to `run.log` on success.

The planning estimate is about 88 minutes. The paired scratch curves cost roughly 41 minutes at the supplied historical 155 minutes per 273.6M paired tokens, plus encoding and scoring. The synthetic suite has 9,600 paired updates with a third model on recall. The plan allows about 23 minutes for these. The rest covers frozen scoring, setup and interventions. Stage ETAs use elapsed time per completed unit, including synchronization for GPU measurements. Curve logs also project all remaining paired tokens at the observed rate. Initial projections include warmup and may change. A 10,740-second watchdog with a 20-second kill grace bounds the job. Neither throughput nor fit on the actual L4 has been verified here.

## What makes a comparison fair?

| Training pair | Parameters, Tron / control | Estimated training FLOPs per token, Tron / control |
|---|---:|---:|
| R11 shapes, 512 positions | 36,001,961 / 36,235,776 | 217,896,960 / 228,092,928 |
| Two layers, width 64, 64 positions | 131,353 / 130,848 | 817,536 / 799,488 |
| Hebbian replacement, same small control | 130,754 / 130,848 | 811,776 / 799,488 |

Both quantities must be within 5%. The R11 ledger counts six FLOPs per matrix multiply-accumulate including the tied projection, triangular attention and both logic passes. Add the outer product and matrix read for the modified model. Adjust attention for shorter training batches. Pointwise work, scans, sorting, optimizer, allocation and data movement cost wall time outside these estimates. Inference work and memory are outcomes. Within-model causal interventions hold trained weights fixed and do not constitute new trained competitors.

R11e at 273.6M tokens favored the transformer on web (1.336 vs 1.305 BPB), chat (0.866 vs 0.819) and wall time (104 vs 51 minutes), in Tron/control order. The older 6M lead and 20M reversal motivate checkpoints around the crossover. The older Slate setup had different components and supervision. R10 used a parser and lookup and provides no learned-only baseline. Round 12 gives models only token IDs. Generators construct targets and evaluation interventions. The model never sees an answer mask, decoded key, task-specific lookup or inference rule.

## Measurements in run order

1. **Decode** — `efficiency.json`. Frozen chat pair, identical random ID prefixes from 512 to 16,384, batch one. After prefill and two warmups, time the same next-token operation 21 times on CPU (four threads, float32) and CUDA (bf16 autocast, synchronized). Report median, sample SD, model bytes, logical carry, backing storage of returned state and extra CUDA peak allocation above warm baseline. CPU bytes cover tensors, excluding allocator overhead and temporary workspace. The actual transformer stores IDs and recomputes a reindexed window. Both carries plateau. This comparison cannot predict latency against a separately optimized KV cache or energy on edge silicon.

2. **Chat recall** — `recall.json`. Score 32 new held names or towns per gap at 0, 64, 576 and 1,088 tokens with competing synthetic names. This differs from the old web distractors. Every greedy token including termination must match. Gold-prefix diagnostics separate initial letters, spelling, later errors and stopping. A second controlled name task exchanges equal-length facts and measures the log probability cost on the same answer, then exchanges only the column state before the last question token. At zero gap it also asks about identical names using familiar wording. A small name effect suggests little usable information. A positive effect with poor spelling suggests a decoding problem. Earlier activation paths can carry the fact around the final column swap.

3. **Internal mechanisms** — `circuit.json`. Freeze web weights. On the same first 2,048 tokens per domain count selected sites and requested second logic passes. Force one or two passes, disable spike inhibition or bypass columns, logic and each plane separately. Measure BPB cost. These are interventions on trained pathways. Site activity alone cannot establish semantic specialization. The gate can save a call only on single-item inference.

4. **State machines** — `algorithm.json`. Fresh model per task and seed (11 and 29), identical training examples, 600 AdamW updates at 0.003, 64 lanes × 64 ticks, 32-way outputs, float32. Score the final tick of 512 new streams per seed at lengths 64, 256 and 1,024. The small control sees its exact last 64 inputs. Training uses all labeled ticks. Width 64 gives one channel per logic site, so the synthetic logic symbol winner is degenerate. The continuous drive and bonds still operate. Check logic effects on the full model before drawing conclusions about symbolic reasoning.

   * Latch predicts the last set/reset bit. New events occur with probability 1/32. Non-events are constant or randomly varying in a separately trained noisy latch.
   * Copy remembers one of eight values through random distractors. Recall queries one of four random key/value pairs. Only the final answer is supervised. The additional Hebbian model replaces the columns with four additive fast matrices, learned write strength, normalized previous keys and current values. It can accumulate noise and stale writes. It has no task-specific gates.
   * Dyck-2 predicts the type removed by an untyped pop, depth capped at eight. Count predicts whether ones outnumber zeros. Parity and mod5 require exact running residues. A majority estimate or local bracket heuristic can work above chance without learning an exact counter or stack.

5. **Session interventions** — `sessions.json`. Reload the trained switch and binding models. Two histories require different outputs after identical observations from tick 16 onward. Test both answers together, individual accuracy, reset, exchanged carry, and separate cuts to columns, plane state, registers and lag. Exchange is equivalent to exchanging predictions because the later inputs match. Private and revised bindings use 64 twin pairs per seed. Revision gives a conflicting second value for the same key, an unseen update pattern. The quiet sensor has just two possible inputs. Follow both up to 65,536 ticks. The busy sensor uses 64 pairs of changing backgrounds. At 1,024 ticks a deterministic windowed control necessarily fails the joint test. Tron still has to learn to use its state.

6. **Long streams and adaptation** — `context.json`. Frozen web pair. Take up to 16,384 tokens each from the first 32 reserved web documents joined by newlines and from Python standard library source with consistently randomized identifiers. The latter tests domain shift. Its original source may have appeared in web training. Each domain is one stream. Report bits per original byte in expanding position bins. Tron carries state. Every transformer prediction beyond the first window uses all 512 previous IDs in reindexed positions. Reuse mathematically identical control scores after a full shared suffix.

   Compare second read to first, then to an unrelated prefix over the first window. At three quarter-stream joins compare continuous scores to reset on exactly the same targets, immediately and one window later. Swap adjacent letters or insert material from the other domain before a fixed target. Compare clean and corrupted absolute BPB and the penalty. Positive gains mean fewer bits. Changing content can explain position trends. The reset and unrelated controls are more diagnostic. This measures adaptation in state, with no gradients or proof of lifelong learning.

7. **Learning curves** — `curves_web.json` and `curves_python.json`. Start both R11 shapes from scratch with the same tokenizer, optimizer schedule and ordered input tape. Reserve the first 32 documents or files and exclude exact duplicate training copies. Python cycles the remaining shuffled standard library files as needed. Record distinct source budget used and stream hashes. The web tokenizer itself has prior web exposure. Count training tokens independently from tokenizer fitting. Use eight lanes of up to 512 tokens, adjusting the last two updates to hit budgets exactly. Seed 11 runs to 1, 3, 6, 10, 20 and 30M. Seed 29 replicates through 6M on the same 30M schedule. Use R11 block scoring with each held document capped at 8,192 bytes. Compare lead changes on seed 11 and early dispersion separately. Curves measure checkpoints on a common schedule, without tuning a separate schedule for each budget.

## Reading the report

Rank by signed margin within comparable units. Accuracy is a fraction. Positive margins favor Tron. Point winners can be noisy. The short summary uses descriptive cutoffs of five percentage points, 0.005 BPB and 10% latency on selected endpoints. Inspect per-seed scores, paired errors, absolute quality and failure cases. Multiple probes and two seeds make this an exploratory screen. A narrow synthetic win warrants replication with a stronger attention baseline and shifted inputs.

I expect better event tracking than exact copying, limited gains after a full window of new natural text, and weaker performance on exact modular operations than on majority. The sample-efficiency crossover could disappear. The most interesting hybrid would give local attention responsibility for copying recent names while training a read gate over persistent recurrent state for remote events. Match total training cost, include recurrent-only and attention-only controls and shuffle the state at evaluation to check whether the hybrid uses it.

## Local verification and reproduction

The synthetic pilot uses the same small dimensions, full updates and evaluation draws as the L4 algorithm stage. It exercises a subset of tasks on CPU. It is separate from the two-update fixture and the pending L4 run. No checkpoint or dataset was downloaded. The BPE test used tokenizers 0.21.4 from a temporary package directory. All 136 CPU tests passed in the 140-test suite with four CUDA skips. Seven prototype tests passed. The end-to-end test also exercises report generation, failure propagation and refusal to overwrite.

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s prototype
.venv/bin/python -m mindbench.discovery --toy --out "$(mktemp -d)/fixture"
```

To reproduce the longer synthetic pilot with one CPU thread per process, use the following from the repository root. The revision check uses 256 pairs at length 64 for the CPU pilot. The L4 session suite uses 64 pairs at both lengths with more state interventions.

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from mindbench.algorithm12 import accuracy, models, train
from mindbench.session12 import Session
from mindbench.state12 import evaluate, retention, twins

torch.set_num_threads(1)
with TemporaryDirectory() as tmp:
    ctx = Session(Path(tmp), None, False)
    ctx.device = "cpu"
    for seed in (11, 29):
        for task in ("latch", "noisy_latch", "recall"):
            print(train(ctx, task, seed, 600, 64))
            for arm, model in models(False, seed, task == "recall").items():
                path = ctx.out / f"algorithm-{task}-{seed}-{arm}.pt"
                model.load_state_dict(torch.load(path, weights_only=True)["weights"])
                model.eval()
                if task == "latch":
                    print(seed, arm, retention(model), evaluate(model, *twins(task, 1024, 1, seed)))
                if task == "noisy_latch":
                    x, y = twins(task, 1024, 64, seed)
                    groups = []
                    for i in range(0, 64, 8):
                        ix = torch.arange(i, i+8)
                        ix = torch.cat((ix, ix+64))
                        groups.append(evaluate(model, x[:, ix], y[ix]))
                    print(seed, arm, {k: sum(g[k] for g in groups)/8 for k in groups[0]})
                if task == "recall":
                    for revision in (False, True):
                        x, y = twins(task, 64, 256, seed, revision)
                        scores = [accuracy(model, a, b[None])
                                  for a, b in zip(x.split(64, 1), y.split(64))]
                        print(seed, arm, revision, sum(scores)/len(scores))
PY
```
