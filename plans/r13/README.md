# Round 13 dispatch

Start all eight numbered packages from this planning commit in the **same checkout on the current branch**. Give each worker only its own ticket. All eight are independent. Keep the committed contracts fixed, use fixtures at unfinished boundaries and run only the ticket's tests. No worktrees or branches. The shared Git index requires explicit paths on both add and commit --only. Do not stage pre-existing untracked files. Leave bench3/__init__.py alone, the package also works as a namespace.

|Ticket|Goal|Exclusive files|
|---|---|---|
|[WP-01](WP-01.md)|Implement corrective fast synapses|`tron3/delta.py`, `tests/test_wp01.py`|
|[WP-02](WP-02.md)|Implement linked episodic slots|`tron3/episodes.py`, `tests/test_wp02.py`|
|[WP-03](WP-03.md)|Implement reward modulated eligibility|`tron3/modulation.py`, `tests/test_wp03.py`|
|[WP-04](WP-04.md)|Implement protected sleep replay|`tron3/sleep.py`, `tests/test_wp04.py`|
|[WP-05](WP-05.md)|Route sparse ticks and broadcast proposals|`tron3/routing.py`, `tests/test_wp05.py`|
|[WP-06](WP-06.md)|Isolate persisted chat profiles|`tron3/chat.py`, `tests/test_wp06.py`|
|[WP-07](WP-07.md)|Build paired capability probes|`bench3/probes.py`, `bench3/tasks.py`, `tests/test_wp07.py`|
|[WP-08](WP-08.md)|Train and report equal compute runs|`bench3/round13.py`, `bench3/ledger.py`, `bench3/report.py`, `runs/slate-v4/l4_round13.sh`, `tests/test_wp08.py`|
|[WP-INTEGRATE](WP-INTEGRATE.md)|Integrate the full Tron v3 pipeline|`tron3/model.py`, `tests/test_wp_integrate.py`|

After every numbered commit passes, run WP-INTEGRATE alone. Reopen a failing package only with its owner, then rerun integration. No parallel edits during integration. Only the integrator wires model.py. Existing 4e89b24 remains runnable until then. No dev-server downloads or remote runs. Keep private tron/ entirely local and outside commits and deployments.

## Final CPU verification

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

The toy command must exercise all stages with generated data. It cannot establish L4 speed, budget fit or accuracy. For the later prepared L4 only, use `cd /data/slate-work-r13 && bash runs/slate-v4/l4_round13.sh`. The report belongs at `/data/slate-work/runs/slate-v4/tron3-r13/TRON3_RESULTS.md`. Chat from that checkout with `/data/slate-work/.venv/bin/python -m tron3.chat --ckpt /data/slate-work/runs/slate-v4/tron3-r13/chat.pt --user misbah`.
