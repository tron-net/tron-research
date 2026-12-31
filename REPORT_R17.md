# Round 17 · Tron and full-context transformer

Run `bash runs/slate-v4/l4_round17.sh` from the repository with CUDA-enabled PyTorch in `.venv` or set `PYTHON` to its interpreter. The launcher selects one GPU, resumes complete jobs and sends TERM after 89m30s with a 15s kill grace. Repeat the command after an interruption. Each job publishes its weights before atomically publishing its JSONL. The runner refreshes `runs/slate-v4/tron-r17-l4/REPORT_R17.md` after each job. To select sizes, append e.g. `--sizes 400k 1M`.

## CPU smoke

Only the 200k reference ran locally. Reproduce with `.venv/bin/python -m bench3.round17 --smoke`. Results below are percentages from three one-shot queries per gap after three optimizer steps with seed 17. They verify execution only. The smoke skipped 100k. All four jobs reproduced every prediction after reloading at 10k.

### 256 names

| Size | Arm | 0 | 100 | 1k | 10k | Bytes at 10k | ms/event at 10k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 200k | tron | 0 | 0 | 0 | 0 | 32,768 | 0.00999 |
| 200k | transformer | 0 | 0 | 0 | 0 | 640,064 | 0.00377 |

### 4096 names

| Size | Arm | 0 | 100 | 1k | 10k | Bytes at 10k | ms/event at 10k |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 200k | tron | 33.3 | 0 | 0 | 0 | 32,768 | 0.00691 |
| 200k | transformer | 0 | 0 | 0 | 0 | 720,072 | 0.00429 |

## L4 protocol

- Five sizes from 200k through 16M use 128, 256, 512, 1024 and 2048 Tron rows. The larger vocabulary adds a third base-16 name digit to both models. The split holds out odd digit sums. Uniform interference excludes only the target name, so other names can overwrite its row.
- Both arms use exactly equal trainable parameter counts within each pair and 1600 AdamW updates. The transformer uses a single pre-norm layer with four heads. Every probe sees the entire stream and itself. Computing just these final positions gives the same logits as separate full causal passes. This avoids a quadratic history mask at 100k. The visible gap in the report is a measured lower bound, capped by the largest requested test.
- The transformer mixes histories of 8, 101, 1001, 10001 and 100001 events. Each batch includes a target at the first position and samples other positions randomly. Eight updates cover 100k. Multiple independent probes share the same history. Tron keeps the eight-event training recipe with random target positions and possible earlier revisions.
- As in Round 16, FLOPs count dense matrix products including attention. Count four operations per weight per input for the initial frozen-feature projection and six for subsequent products including backpropagation. Exclude elementwise functions, routing and optimizer work. Tron receives as many complete examples as fit the transformer budget. The production difference is below 0.001% in every pair. JSONL records the budget and actual estimate.
- Each seed tests 24 streams through 10k and three separate 100k streams, balanced across map, preference and conditional tasks. Chance is 12.5%. At 10k reload the state, teach one changed answer and query immediately. Timing amortizes writes and one read across events, excluding serialization. The transformer stores raw history and recomputes projections on read. Bytes exclude model weights and temporary activations.
- Capacity uses four sets per seed and powers of two through 512. The 256-name test uses all names at 256 facts and omits 512 since distinct keys are impossible. Other counts use held-out names. The generated report gives seed means and two-sided 95% Student intervals for seeds 17, 117 and 217. The 100k estimate has only nine total decisions.
