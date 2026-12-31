# Tron research

Tron (Topologically Rewiring Organismic Network) by Misbah Khursheed. This repo has every Tron implementation, experiment and paper so far.

## Papers (`tron/`)
- `Tron-original.pdf`, `tron-v0.pdf`, `Tron-v1-latest.pdf`, `TRON-v2.pdf`, with plain-text copies and the v1 architecture overview image
- `tron-0.1.0-beta/`: the first Tron engine release

## Implementations
- `tron3/`: Tron v3 (field planes, plastic columns, delta-rule fast synapses, episodic slots, reward-modulated eligibility, sleep replay, sparse routing, per-user profiles, event memories r15–r18, rewiring graph and hybrid scaffolding r20), with `TRON3_DESIGN.md`
- `bench3/`: benchmarks and experiment drivers for rounds 13–20 (teach-then-remember, corrective memory, capacity, learned topology rewiring)
- `tron_mnist/`: pure-Tron MNIST learner plus a kNN baseline (`TRON_MNIST.md`)
- `slate/`, `mind/`, `mindbench/`, `prototype/`, `v1-rejected/`: earlier Slate and Tron prototypes
- `plans/`: design plans (r13, r19 Tron model roadmap, r20 hybrid plan)
- `runs/`: launch scripts, reports and metrics; `tests/`: unit tests

## Results
Round write-ups are in `V4_ROUND*.md` and `V4_RESULTS.md`. Highlights: one-shot binding and 100% corrections (r15), retention through 100k events with fixed state (r18), and learned topology rewiring passing every Stage 0 kill check (r19). Tron v3 still trails an equal-FLOPs transformer on plain next-token language modelling (r13).
