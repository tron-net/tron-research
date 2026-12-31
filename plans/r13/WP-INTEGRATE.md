# WP-INTEGRATE — Integrate the full Tron v3 pipeline

## Boundary

Own exactly `tron3/model.py`, `tests/test_wp_integrate.py`. Create or edit only these paths. Read your files, this ticket, `tron3/interfaces.py`, `tron3/model.py`, `tests/testTron3.py`, `mind/model.py`, `TRON3_DESIGN.md` and all tracked tron3, bench3, mind, mindbench, slate, tests, prototype, runs/slate-v4 and plans/r13 files. Start only after all eight commits. Treat worker outputs as read-only. No network, downloads, L4 access, private tron/ access or edits to legacy code. Use temporary directories for test output.

## Contract and work

After WP-01 through WP-08 verify each commit and test first. Connect their modules without changing interfaces or checkpoint parameter keys. If a worker implementation fails its contract, report exact reproducer to that owner for correction before retrying. Never edit a worker path. Keep R11/R12 entry points intact.

Preserve Settings, SWITCHES, winner, correct(address,value,rate,initial), Synapses(c).forward(x,state,reward), Tron3(c).forward(ids,state=None,reward=None) -> (logits, state) and flops(). Keep Settings and SWITCHES defined in model.py. Avoid circular imports with interfaces.py by importing registry and types inside functions after module initialization. Delegate correct to tron3.delta.correct. Resolve REGISTRY dotted names locally with importlib, instantiate one shared router for adaptive/sparse, Workspace(width), and four modules on columns as delta, episodes, modulation, sleep with same mutable c. Keep project D->56 and read 64->D. Ensure state dict compatibility with prototype. Preserve embedding scaling, plane loop, middle insertion after plane (layers-1)//2, one four-group logic pass, Router then optional x+=workspace(rms(x))/sqrt(layers), remaining planes and tied logits. Replace old inline implementations.

Process middle memory in chunks <=128. Reproduce projection split (16,8,16,16) after rms, fp32 raw,key,v,pred. Set address=winner(raw), key=normalize(key,eps=1e-6), value=tanh(v), forecast=tanh(pred). Shift address,key,forecast with previous from state or zero to obtain write, lag, old forecast. error=value-old_forecast, surprise=mean(error²,-1,keepdim=True), novelty=1-dot(key,lag), rate=sigmoid(pred[...,0:1]+surprise), salience=sigmoid(pred[...,1:2]+novelty+surprise-1.25). Slice reward [T,B] or None. Build Features in declared order. Compute model.forecast_loss as mean squared error of old forecast against detached value over valid prior cues, denominator clamped to one, zero when modulation off. Accumulate numerator/count across chunks. Preserve gradients inside chunks and truncate at boundaries.

Call delta and modulation if enabled, episodes if episodes OR sleep, sleep only if enabled with the returned Bank. Read before writes. Concatenate delta, episodes, modulation, sleep values in that order with zeros for disabled outputs. Add projected read to x. Combine disjoint tails plus detached compact final address,key,forecast. State=(list of plane (lag,register) pairs, memory dict), never retain Bank. Expose model.cost from Route and model.stats as fresh detached scalar sums over chunks plus route stats. Include zero defaults for disabled counters. Ensure no previous forward retains graphs beyond current loss. Test all-off, each switch independently, sleep without episodes and profile continuation. Keep winner selection over slots only. No target input.

Preserve flops()=6*(width*vocab+MAC(output)+MAC(planes)+4*MAC(logic)+MAC(columns)+MAC(router.route)+(k+2*int(adaptive))*MAC(router.tick)+int(workspace)*MAC(workspace)), MAC sums Linear weight elements, k=4 sparse else 8. Verify full shape 228092928. Inspect driver for all-on training, nonzero stats and gradients, exact 62_418_000_000_000_000 target within half a token, historical web boundary with chat remainder (quoted components sum short by 1e12), matched-token views, one-pass data, no screen inheritance, 1h/6h limits, final checkpoint, language and capability tables and failure statuses. Do not start training on L4. Print future command cd /data/slate-work-r13 && bash runs/slate-v4/l4_round13.sh in handoff.

## Execution constraints

All Tron tensors are time-major [T,B,...], ids are long, each lane independent. Learned inputs only, no parsers, answer tables, canned replies or attention over past tokens in Tron. Constant retained bytes per lane. No per-token host sync, .item(), CPU copies, tensor-dependent Python branches or CUDA nonzero in hot paths. Use bf16 autocast for CUDA projections, fp32 for scans, softmax, losses, norms and reductions, int64 for clocks. Use chunked vector operations and parallel affine scans where applicable. CPU single-thread seeded unittest fixtures, no external assets.

## Acceptance

Exercise >256 ticks vs irregular chunks and one-token steps (fp32 atol/rtol 2e-5), prefix invariance, device reward timing, independent lanes, bounded tail storage, switch resets, genuine changes from clearing each bank, finite nonzero gradients through all active paths, bf16 smoke, profile save/load/delete, full MAC check, registry imports in both orders and every required toy report family plus failure on incomplete output.

Run this exact final check from the repository root. A nonzero exit blocks completion.

```bash
(
set -eu
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=1
bash -n runs/slate-v4/l4_round13.sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s prototype -v
tmp=$(mktemp -d)
.venv/bin/python -m bench3.round13 --toy --out "$tmp/run"
test -s "$tmp/run/TRON3_RESULTS.md"
.venv/bin/python -c 'import json,sys; assert json.load(open(sys.argv[1]))["complete"] is True' "$tmp/run/status.json"
printf 'hello\n' | .venv/bin/python -m tron3.chat --device cpu --ckpt "$tmp/run/chat.pt" --user smoke
.venv/bin/python -m tron3.chat --device cpu --ckpt "$tmp/run/chat.pt" --user smoke --delete
git diff --check
)
```

- [ ] All specified behaviors and negative controls tested, command passes.
- [ ] Check diff for owned paths only. Preserve unrelated staged and untracked work.
- [ ] Commit as Misbah Khursheed using configured identity on the current branch. No branches, worktrees, add -A, broad staging, reset, rebase, stash, checkout, amend or cleaning. Use --only with explicit paths to exclude concurrent staging. If index busy, wait and retry, never remove locks.
- [ ] Record resulting commit hash and test outcome, then stop.

```bash
git add -- tron3/model.py tests/test_wp_integrate.py && git commit --only -m "R13 Integrate the full Tron v3 pipeline" -- tron3/model.py tests/test_wp_integrate.py
```
