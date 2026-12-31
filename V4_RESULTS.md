# Slate v4: generated-data CPU checks

PyTorch 2.6.0+cpu, FP32, one thread per process. **No L4 tests or
measurements.** This is a debugging fixture, not natural text and not an
independent qualification set. Model and training seeds are reset per arm.
Data seed 42 generates ten 8-byte clauses per document: random letters with
case constraints, delimiters, a repeated pair and a digit determined by the
pair. ByteRent learns 320 IDs from training documents only. The held-out
sample is just four documents (280 labels, 320 bytes). It is easy for tiny
differences to be noise. [Commands and ledger](README_SMOKE.md).

## Same data and 64 updates

Seed 17, AdamW peak .003, 4,775 scored IDs, 6,240 bytes per arm. These
are **final held-out** losses, not the training loss on a changing last
batch. Use the `--protocol steps` sanity command in the runbook.

| Arm | Parameters | Nats/ID | BPB | CPU train IDs/s |
|---|---:|---:|---:|---:|
| Slate v4 diffuse, adaptive | 17,137 | 2.9030 | 3.6646 | 7,449 |
| Slate v4 diffuse, CE | 17,137 | 2.9035 | 3.6653 | 8,453 |
| Signed transport | 17,137 | 2.9031 | 3.6648 | 7,881 |
| Dual clocks | 17,137 | 2.9631 | 3.7405 | 7,457 |
| Threshold | 17,137 | 2.9877 | 3.7716 | 7,843 |
| Slate v3 | 17,350 | 3.5295 | 4.4555 | 3,603 |
| Transformer | 17,376 | 3.1111 | 3.9274 | 16,460 |
| Mamba-style | 17,128 | 3.1051 | 3.9198 | 13,113 |

V4 reached lower held-out loss than the transformer in the same number
of updates, **not faster wall-clock training**. Runs shared the host;
these rates include update overhead and are not controlled speed benchmarks.
On the first training pack after 64 updates the default full-parameter
gradient cosines against CE were +.054 next, −.050 ahead, −.063 balance
and +.046 budget. Negative means local descent on the isolated term would
raise CE to first order in parameter space. The adaptive guard acts on
router scores only; it cannot guarantee parameter-space alignment.

## Equal estimated FLOPs, not equal data volume

The first implementation repeated a partial CE backward. At .003 and
~1.41 GFLOPs it scored 2.3204 BPB after 136 updates vs 2.0937 for CE-only
after 171. Reusing the CE adjoint eliminated the duplicated pass. The revised
ledger also charges CE for raw term logging. The scalar path remains a test
oracle. These are two protocol versions, not a measured kernel speedup.

The final `--v4 --tiny` command tried .0003, .001 and .003. All arms
selected .003 by validation BPB. The 15 trials completed in about 25 s
including preflight on this CPU host. The 32 kernel cases used fallback,
initial v4 calibration was 5.8043 nats/ID. The GPU path remains unverified.

| Arm | Updates | IDs | Estimated GFLOPs | Held-out BPB |
|---|---:|---:|---:|---:|
| Transformer | 134 | 9,978 | 1.4089 | 2.6744 |
| Mamba-style | 165 | 12,175 | 1.4026 | 1.9797 |
| Slate v4 default | 170 | 12,521 | 1.4061 | 2.1032 |
| Slate v4 CE | 170 | 12,521 | 1.4037 | 2.0980 |
| Slate v4 fixed | 170 | 12,521 | 1.4061 | 2.1042 |

Because the optimum was on the boundary, an expanded seed-17 search
(`--rates .0003 .001 .003 .006 --arms default ce`) also tested .006.
All four selected .006, still a boundary. The transformer improved to 2.1760,
Mamba-style to 1.5054, default to 1.7931 and CE to 1.7851. Do not describe
this as a fully tuned baseline.

## Replication and interventions

With .006 frozen for all arms, same generated corpus, seeds 17, 41, 83:

```bash
for seed in 17 41 83; do
  ./smoke_test.sh --v4 --tiny --seed "$seed" --rates .006 \
    --arms default ce fixed event eventCe isolated --out "runs/slate-v4/paired-$seed"
done
```

| Held-out BPB | 17 | 41 | 83 | Mean |
|---|---:|---:|---:|---:|
| Transformer | 2.1760 | 2.2139 | 2.2530 | 2.2143 |
| Mamba-style | 1.5054 | 1.5260 | 1.5327 | 1.5214 |
| Default | 1.7931 | 1.7001 | 1.7516 | 1.7483 |
| CE | 1.7851 | 1.7056 | 1.7429 | 1.7445 |
| Fixed | 1.7494 | 1.6307 | 1.7859 | 1.7220 |
| Event | 1.8159 | 1.7866 | 1.7426 | 1.7817 |
| Event CE | 1.8062 | 1.7739 | 1.7054 | 1.7618 |
| Isolated | 1.7669 | 1.6688 | 1.7864 | 1.7407 |

The fixed loss's mean gain over CE was .0225 BPB, smaller than the paired
sample SD .0600. Adaptive weighting did not improve the mean. Removing
lateral edges did not hurt the mean either (isolated got one more pack).
There is no demonstrated benefit from either mechanism yet. The strongest
control here was Mamba-style. Separate execution tests processed 262,144
generated IDs in 512-ID tiles with unchanged live state storage; this tests
allocation and finite output, **not recall**. All claims beyond this fixture
remain subject to the [qualification gates](SLATE_GATES.md).
