# Round 19 · Tron Stage 0

**Scaling remains blocked pending a complete run.** [The approved plan](plans/r19/TRON_MODEL_PLAN.md) at `3e2b1e2` defines the experiment in §3. This round tests whether delayed color answers teach a controller to keep, redirect and detach links. A pass buys a text trial only.

## Run on one 24 GB L4

From the repository root with CUDA-enabled PyTorch and NumPy already installed in `.venv`, run

```bash
R19_USD_PER_HOUR=2.50 bash runs/slate-v4/l4_round19.sh --resume
```

Use `PYTHON` to select another existing environment. The launcher selects the first visible GPU and checks for one L4. It writes [REPORT_R19.md](runs/slate-v4/tron-r19-l4/REPORT_R19.md) in the run directory. The first line gives the verdict. The program exits after reporting, including on a scientific KILL. Use the verdict to decide on scaling. A timeout, exception or missing report blocks scaling.

Confirm an all-in hourly upper bound before launch. The example budgets $2.50/h, sufficient for two hours at that bound with no additional charges. Raise the setting if the quote is higher. Include any fixed costs in `R19_EXTRA_USD` and previously unmetered billed time in `R19_EXTRA_SECONDS` on the invocation that incurs them. These are incremental. Preserve the whole output directory across retries. The watchdog uses the earlier of 110 cumulative minutes and the remaining $5 divided by the rate, reserves ten seconds, then allows five seconds between TERM and KILL. A lock excludes concurrent runs. An interrupted supervisor charges elapsed time through the next start. See `budget.json` and `billing.jsonl`. The launcher controls job lifetime. It cannot inspect provider invoices or stop a separately rented VM. Use a job that releases the instance on exit and include provisioning and teardown in the budget.

Allow roughly **5–15 minutes**, an estimate from the CPU pilot, with no L4 measurement yet. The first 100 updates and 16 separate F=16 pilot episodes produce a fresh forecast on the target host. The estimate charges three evaluation passes at the largest fan-out to allow for failure diagnostics.

## Verify locally

```bash
.venv/bin/python -m unittest discover -s tests -p test_round19.py -v
bash -n runs/slate-v4/l4_round19.sh
.venv/bin/python -m bench3.round19 --smoke --out /tmp/tron-r19-smoke
.venv/bin/python -m bench3.round19 --smoke --out /tmp/tron-r19-smoke --resume
```

The module defaults to CPU. Omitting `--smoke` selects the full plan. Use a fresh directory for a different configuration. The L4 launcher always runs the full plan.

The local smoke used seed 19, 100 updates of 128 examples, 16 dev examples and four test episodes per fan-out. Wall time was 4.56 s including startup. Training took 1.84 s and the 16-episode forecast sample took 0.37 s. All three fan-outs had 100% live joint, copied-throughout and detached joint accuracy, zero stale answers and one changed row. Each intervention cut the intended accuracy by 100 percentage points. Joint successes per write through noise were 1, 4 and 16. The direct transformer had zero joint live successes in this small sample. The transformer controller scored 25%, 0% and 0%. These short runs do not estimate final model quality.

## What runs

* `bench3/learn19.py` embeds the instruction and feeds its last nonpadding GRU state to four logits. The same input distribution mixture and learned row-softmax operation tables produce the two answer losses. No action or edge labels enter training. The four choices in order are follow A, follow B, copy A and copy B. Deployment evaluates each distinct instruction once in a frozen batch and reuses its hard decision. Operation rows also use lowest-index argmax.
* `bench3/events19.py` generates shuffled 64-ID timelines with paired live and copied leaves. An independent reference uses closures to distinguish a fixed value from a late lookup. PCG64 and Torch use 19, 119 and 219. Dev and test streams add 1,000 and 2,000. Each seed gets 2,000 fresh one-hop batches, 256 dev examples and 512 test episodes per F in 1, 4 and 16. Test contains F live and F copied leaves. The independent pilot uses 3019 and dev wording.
* `bench3/state19.py` stores three 64-byte arrays with 255 for absence. A copy stores the parent's current output before applying the child's operation. Only the destination array rolls back on the restore intervention. A missing input yields 255. Each executor serializes and reloads after the first shift and 128 unrelated writes. The pointer dictionary and eager cache must match every Tron answer. The exact-action, exact-operation oracle must match the reference. A pointer tie establishes equivalence.
* `bench3/plain19.py` trains an unrestricted-history causal transformer directly on color answers. Each one-hop record has two source writes, six padded words with endpoint and operation fields, a probe, two changed writes and a final probe. Parallel test probes cannot see each other. The largest generated input is 464 positions within a 512-position buffer. No record is shortened. The report charges the full five-int64-field input history separately. An additional transformer controller in `learn19.py` uses Tron's graph interface to isolate instruction understanding.
* All three models see identical ordered one-hop examples, optimizer settings and answer targets. Direct-transformer node renaming uses a separate deterministic stream. The controllers need only the two candidate colors for training. Source and candidate permutations make unused IDs irrelevant. No checkpoint selection uses dev or test results.

|Model|Parameters|Training matrix FLOPs per example|
|---|---:|---:|
|Tron|6,916|222,720|
|Transformer controller|6,859|223,968|
|Direct transformer|6,964|222,336|

The estimates count six FLOPs per training matrix multiply-accumulate including backward, all padded positions, dense attention scores and value products, both transitions and output projections where applicable. They exclude embedding lookups, reductions and elementwise work. The direct model uses two width-12 layers, three heads and inner width 28. The controller uses one width-30 layer, three heads and inner width 37. Inference history and compute differ.

## Reading the evidence

`bench3/proof19.py` pairs all controls on identical episodes. Live joint accuracy requires correctness both before and after redirect. Preserved copies must be correct at all four probes. Detached joint accuracy uses the last two probes. Stale counts returns of the prior gold color over all changes in truth. Gain through noise requires all first three probes correct, divided by redirect writes. The three causal drops compare post-redirect accuracy on live leaves for restore and forced snapshots, and on copied leaves for forced links.

Every seed and F must reach 95% live joint, 98% preserved, 90% detached joint, at most 5% stale, exactly one written and changed redirect row, and at least 50 percentage points on each drop. Point estimates decide. Paired percentile intervals resample whole episodes 10,000 times within each full cell. A miss triggers separate train-wording and true-action replays with learned operations fixed. Neither can rescue the original verdict.

Payload bytes exclude model weights and instrumentation. Allocated bytes include Python bytearray overhead or dictionary and tuple storage with shared small integers excluded. Costs count logical row accesses, including copy reads and eager reverse-index scans. Writes include no-ops. Changed rows count actual differences per update. Eager charges each cache and index entry written. Pooled p95 microseconds cover executor calls, excluding controller inference, serialization and logging.

`manifest.json` records the configuration. `metrics.jsonl` logs training losses, forecasts, dev, cells, diagnostic summaries and verdicts. Resume can repeat log entries by seed and step. Atomic checkpoints include weights, optimizers, step and PCG state at least every 500 updates or 29 minutes, and at training completion. The final models are deterministic on resume in CPU tests. Each seed saves hard decisions and an atomic summary per cell. Missing or shortened trace files invalidate that cell on resume.

Under each cell, `main/` holds `events.jsonl`, `queries.jsonl` and `episodes.jsonl`. Event rows contain node and color for writes, or destination, A, B, wording, gold action, Tron action and transformer action for commands. Query rows record gold, the direct answer and each executor's answer and visited nodes. Episode rows supply the paired statistics. The `train/` and `gold/` directories contain failure diagnostics.
