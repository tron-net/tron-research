# Round 11e — equal-token transformer control

Run on the L4 from the updated checkout.

```bash
cd /data/slate-work-r11 && /data/slate-work/.venv/bin/python -m mindbench.run \
  --out /data/slate-work/runs/slate-v4/tronchat-r11/ --control-only --match flops
```

The default remains `--match time`. In FLOPs mode the transformer makes one
pass per stage, with learning-rate decay based on token progress. Each stage
must match TronChat's tokens exactly and reach at least its estimated FLOPs.
Wall time is reported separately.

The original temporary tapes disappeared at exit. Control-only reads
`tron_metrics.json`, the tokenizer in `chat.pt` and the replies in
`tron_samples.txt`. It rebuilds batches in source order with the recorded
seed and checks the chat holdout counts and stage target totals. New runs
also verify SHA-256 for the first 16 batches (or fewer for short stages)
and the full tape when rebuilding. Legacy runs lack hashes, so exact identity
depends on unchanged source data and order, especially the unpinned chat stream.

Check `complete`, `budget_matched` and both stages' `replay_steps` in
`metrics_eqflops.json`. The other outputs are `transformer-web-eqflops.pt`,
`transformer-eqflops.pt` and `side_by_side_eqflops.txt`. Existing outputs
with these names block a rerun.

CPU check with local fixtures only

```bash
out=$(mktemp -d)
.venv/bin/python -m mindbench.run --toy --out "$out"
.venv/bin/python -m mindbench.run --toy --out "$out" --control-only --match flops
.venv/bin/python -m unittest discover -s tests -p testMind.py
```
