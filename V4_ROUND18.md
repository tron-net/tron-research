# Round 18 · Constant-state associative recall

Round 17 routes a name to `key % rows`. At vocabulary V with R rows dividing V, each unrelated event hits that row with probability (V/R − 1)/(V − 1). At V = 4096 and R = 2048 the chance of zero hits in 10k is about 8.7%. At R = 256 it is below 10⁻¹⁵. This explains the pressure on the corrective bank. Round 17 uses soft gains, so a hit needn't destroy a fact completely. The smaller-bank controls here isolate collisions with hard replacement.

## What changed

Both models align the event at its marker. The transformer receives all fields, including filler and two base-eight digits for the high name token. Tron separates a 64 × 16 × 16 product address from a learned value. A two-hidden-layer encoder maps the two candidates and feedback to 16 binary activations using a straight-through tanh gradient. The decoder learns to use those bits and the query condition. This assumes the structured field layout and a bounded name universe. The address is deterministic. New names outside the 14-bit domain would require changing the routing scheme.

The bank writes three copies of a signed 16-bit word. Bitwise majority repairs any one damaged replica. An accepted correction replaces all copies immediately. Training selects the last accepted write to each requested address. Streaming uses a blockwise maximum over event positions and stores only the packed words between calls. No attention or history is used by Tron. Distinct names cannot evict one another in the full bank. Longer gaps therefore test implementation invariance and the learned codec. They cannot improve address separation.

A three-logit gate learns from the feedback-presence truth table with a binary cross-entropy auxiliary loss. Feedback 0 and 1 are both valid. **Every Round 17 distractor is itself a rewarded demonstration for another name.** Ignoring those selectively would require an extra relevance signal. The original test accepts all of them. A separate control inserts an unreinforced same-name conflict (feedback 2) after 10k and forces the gate open for comparison. A second control flips one replica and compares majority with a raw read. Neither intervention changes the main benchmark.

## Capacity

For N known keys and eight independent answers, lossless storage needs at least log₂(8ᴺ) = 3N bits. If membership must also be recovered for an arbitrary N-subset of V names, add log₂ binomial(V,N) bits. This task only queries taught names. The dense 16,384-name minimum is 6,144 bytes. Tron uses 98,304 bytes, 16 times the minimum, including redundancy. Its address limit is 16,384 simultaneous facts assuming perfect coding. A single replica costs 32,768 bytes and suffices without corruption. The sweep measures up to 1,024 facts, so it cannot certify accuracy at the address limit.

At 400k, folding the same checkpoint into 256, 2,048 and 8,192 rows uses 1,536, 12,288 and 49,152 bytes. For each sampled capacity set the report counts U occupied rows. Only U final values survive. Independent erased values score 1/8 in expectation, giving an ideal expected ceiling of (7U/N + 1)/8. The tables pair that ceiling with measured accuracy and tensor bytes. At 256 names the maximum distinct set is 256, including training names. Other capacity sets use held-out names.

## Training and comparison

Each arm trains one mixed checkpoint per size and seed. The 1,200-step curriculum rotates vocabulary and mixes length 8 with 101, adding 1,001 in the second half. Both models extrapolate to 10k and 100k. The 400k short and single controls separately cap training at length 8 or use only 16,384 names. Complete episodes are admitted against the cumulative transformer matrix FLOP budget. Residual budget carries forward. No episode is shortened. The estimator follows Round 17, counting forward and backward dense products and attention, excluding routing, elementwise work, optimization and evaluation. All sizes match parameters exactly across arms and estimated compute within 0.003%. The evaluation uses unchanged Round 17 streams and parity splits.

The transformer keeps one pre-norm causal block with independent final queries. To address wide-model instability it adds parameter-free final normalization, reduces positional amplitude from 0.15 to 0.025, scales peak AdamW LR by min(1, √(192/width)) from 0.001, warms up for 60 updates and decays near the end. The original cause is unconfirmed. The report flags any seed below 25% over the last 100 short training batches. The recent training score pools vocabularies. CPU bf16 on a repeated 16M microbatch went from 1/16 to 16/16 correct in 12 updates with four-step warmup. Generalization at 16M remains unverified.

## Run

From the repository root with the local virtual environment installed, run

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 .venv/bin/python -m unittest tests.test_round16 tests.test_round17 tests.test_round18
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m bench3.round18 --smoke
bash runs/slate-v4/l4_round18.sh --resume
```

The last command is for one L4 only. It uses bf16 autocast and stops after 3,580 seconds with ten seconds for forced shutdown. Each complete job atomically publishes checkpoint and per-seed JSONL files in `runs/slate-v4/tron-r18-l4/`. The runner refreshes `REPORT_R18.md` and `summary.jsonl` after each job. Restarting skips completed jobs. Each regular gap has 24 decisions per seed, 100k has three, and capacity uses four permutations. Intervals are unclipped 95% Student t intervals over seeds 18, 118 and 218. Timing includes cumulative writes and one read divided by stream events. Bytes exclude weights, temporary activations and serialization overhead.

## CPU smoke only

400,512 parameters each, seed 18, 240 steps, 16.65 seconds elapsed. The tiny recall probe has three decisions per vocabulary with shared random draws. Tron scored 2/3 at every gap through 10k and 3/3 on corrections across each vocabulary. Transformer scored 1/3, 0/3 and 1/3 at 10k in ascending vocabulary order. Both preserved every prediction on reload. At 1,024 facts Tron scored 96.7% for both larger vocabularies against a 100% ceiling. Transformer scored 61.2% and 62.2%. These are pipeline checks. No GPU sweep was run on the development machine.
