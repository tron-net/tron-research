# Slate v4 round 3 — time versus content

No default change or scaling recommendation. All new measurements are FP32
CPU, PyTorch 2.6.0+cpu. No L4 results for v4. The live 3.91/3.45/3.87
numbers are v3-era **train** BPB, not comparable with these held-out tests.

## Audit and method

* Repeated the five-seed Shift comparison before edits: band 1.31308,
  Mamba-style + imprint 1.22123, phase + imprint 1.36991. The 64-update
  Grammar BPBs also reproduced for band and Mamba-style with and without
  imprint and phase + imprint. The previous log is a summary, not a raw
  trial archive. In particular the augmented Mamba-style control was not
  the lowest Grammar row: its plain counterpart scored 1.308.
* `unpack` shifts each document; target-only scores include both mixtures.
  The `recent` objective only supervises targets already in the shortlist,
  a weak fit for a changed alphabet. Shift changes answer **bytes**, not
  necessarily IDs: the tokenizer learned entire training clauses as well
  as fragments. Test has 2,497 IDs for 2,960 bytes. Some other clauses
  can also put a correct answer in the recent histogram. Shift alone
  cannot establish non-copy generalization.
* Same study budget as [round 2](V4_ROUND2.md): 1.4113 estimated GFLOPs
  per training trial, whole-pack prefixes, 17.1–17.5K parameters, common
  order, seed 17 selects LR by total dev BPB; means on 101/131/151/181/211.
  Shared small test documents, repeated model exploration, no uncertainty
  over data. No hardware calibration, optimizer or memory traffic in the
  ledger. Different arms see slightly different numbers of training bytes.
  These are screens, not [qualification](SLATE_GATES.md).

## Where information gets lost

Phase adds a learned FIR delay `h` to projected content before sparse
selection and tanh. Even a useful delayed lane can lose its direct path.
`bridge` adds **h alone** to the current field and prior trace before the
SiLU read gate. This costs H adds per plane forward, no extra state or
parameters. `bridgeDrive` also includes the undelayed projection. `broad`
redistributes 2×20 into 1×40 lanes (proxy 9×2048 → 6×3072); `broadPhase`
removes only the bridge. All retain the learned readout. `bridgeNeural`
adds 0.25 times full neural CE before copy mixtures to ordinary mixture CE
in training only, charging 10V additional training operations per ID.

| Mean test BPB | Grammar | Echo | Shift |
|---|---:|---:|---:|
| Band (round 2) | 1.457 | 2.373 | 1.313 |
| Band + imprint (round 2) | 1.410 | 1.924 | 1.325 |
| Mamba-style + imprint (round 2) | 1.325 | 1.894 | 1.221 |
| Phase + imprint (round 2) | 1.359 | 1.895 | 1.370 |
| bridge | 1.347 | 1.898 | 1.325 |
| bridgeNeural | 1.340 | 1.897 | 1.335 |
| broadPhase | 1.352 | 1.893 | 1.330 |
| broad | 1.360 | 1.895 | 1.224 |
| broadNoTape | 1.363 | 1.895 | 1.249 |
| broadPlain (neither copy mechanism) | — | — | 1.267 |
| broadZero | 1.339 | 1.894 | 1.354 |
| broadSoft | 1.341 | 1.895 | 1.314 |
| broadCold | 1.342 | 1.898 | 1.289 |

Shift: broad and broadPhase had 157 updates, 12,469 IDs, LR .024 and
17,194 parameters each. The bypass helped in 4/5 pairs. Broad beat band
in 4/5 but Mamba-style + imprint in only 2/5. BroadDrive dev 1.296 vs
broad 1.193; no replicated claim. Weakening the staggered tap initialization
to zero or .25, or lowering readout std from .35 to .1, hurt Shift. Extra
neural supervision slightly helped Grammar but hurt Shift. The three
initialization variants hit the .048 Grammar LR ceiling.

## Content registers and the counterexample to fixed timing

Remap uses two random keys followed by 0–4 distractor digits, `=`, two
fixed random permutations of the keys in disjoint alphabets, then `;`.
Raw byte IDs (320 output classes as before), no merges. The test consists
of 2,779 bytes. Answer BPB averages only the two transformed positions
per clause, *not* conditioned on their alphabets. Selection still uses
total dev BPB. This probes variable offsets in a familiar distribution,
not unseen permutations. The wide bridge actually hurt here.

`register` starts from broadPhase. The sparse field still transmits the
delayed signal spatially. Instead of writing that same sparse result into
memory, store each channel's **current, undelayed projection** `z0`:
`r = sigmoid(decay - 1); M = (1-r) Mprev + r z0`. Read only the prior
register alongside the instantaneous field. A channel can write and hold
content without winning top-k, or overwriting it with the next delayed
wave. The bias favors retention; charge H extra subtracts per plane. No
new weights, states or token-pair operations. The old ±2 trace bound no
longer applies: the convex update is bounded by past projected magnitudes.
Reset masks both prior and keep. `registerBridge` also adds the direct
delay, `registerSoft` does so at .25 initial taps. Neither improved Shift
(1.195 / 1.214) or Remap (1.964 / 1.956).

| Remap | Overall | Answers |
|---|---:|---:|
| Band | 1.763 | 0.150 |
| Band + imprint | 1.742 | 0.042 |
| Mamba-style | 2.382 | 2.660 |
| Mamba-style + imprint | 2.221 | 2.025 |
| phaseImprint | 2.199 | 1.931 |
| broadPhase | 2.074 | 1.408 |
| broad | 2.292 | 2.337 |
| broadPlain | 2.344 | 2.559 |
| register, initial grid | 1.753 | 0.107 |
| register, expanded grid | 1.817 | 0.241 |
| registerPlain | 1.807 | 0.300 |
| registerSelf | 1.886 | 0.496 |
| registerNoTape | 1.782 | 0.095 |

The initial .006/.012/.024/.048 sweep selected .048 for register.
Expanding to .096 and .192 changed that to .096 (dev 1.777 vs 1.784),
which regressed on replication. Do not silently select .048 by test.
Self and NoTape also selected the .096 edge of their five-rate screens.
The augmented transformer still leads. The large change from broadPhase
to register includes the clock bias and LR, not just write selection.

On Shift, register at .024 achieved **1.149** (1.176, 1.174, 1.180,
1.103, 1.111). Paired relative reductions vs band 12.50 ± 2.43% (5/5),
vs Mamba-style + imprint 5.81 ± 5.23% (4/5), sample SD, not confidence
intervals. Same steps, tokens, parameters and estimated cost as broad.
Without tape 1.153; without either copy path 1.237; isolated 1.231.
Grammar 1.282 at .024, Echo 1.895 at .048. Removing edges gave
1.292 / 1.893: no consistent geometry evidence.
Without either copy path Grammar improved to 1.258 but Echo fell to 2.369.
Holding LR fixed at .024 on Shift shrinks the isolated gap (1.158)
and improves plain to 1.189. At .048 on Remap isolated scored 1.778
and no-tape 1.757. The selected recipes overstate some mechanism effects.

## CPU learning speed and implementation

Grammar, 64 updates, 4,775 IDs / 6,240 bytes, common .012 LR, one thread,
one sequential study, same five seeds. Median training speed including
optimizer, excluding evaluation and checkpoints. Short host timings, not
equal FLOPs or equal wall time. CPU tests overlapped the start of this run.

| Model | Mean BPB | IDs/s |
|---|---:|---:|
| band | 2.323 | 25,763 |
| bandImprint | 1.991 | 20,511 |
| mambaImprint | 1.745 | 15,459 |
| phaseImprint | 1.841 | 8,010 |
| broad | 1.746 | 11,615 |
| register | 1.806 | 11,635 |
| registerNoTape | 1.809 | 12,036 |
| registerPlain | 2.046 | 13,556 |

One wide plane reduces launch and autograd overhead but still trails the
controls in throughput. The CPU 2×2 unsigned stencil now uses two XOR
destinations instead of four masked directions. At 80 rows × 4 sites × 10
lanes, k=2, median forward+adjoint over 300 iterations was 476–478 µs
vs 813–815 µs reference in two alternating comparisons on a busy host.
Single traces skip a redundant mean. Triton reads now combine reset,
optional bypass and SiLU gating, and register clocks take strided projection
views with fused logit offset. CPU tests do **not** validate Triton speed,
compilation or BF16. Preflight requires dispatch and checks adjoints.

Proxy CPU check: 96 generated IDs, documents 41+55, full vs target-only
agreement and finite CE gradients for bridge, broad, broadPlain and register.
Register: 46,511,026 parameters, initial NLL 9.9031 nats/ID. Not training.
The proxy has more planes, four instead of sixteen taps and a much larger
vocabulary. Require [prepared L4 screens](README_SMOKE.md), calibration,
comparable tuning and natural-text evaluation before changing defaults.

### Reproduction

```bash
for fixture in grammar echo shift remap; do
  .venv/bin/python -m slate.study --fixture "$fixture" \
    --arms band bandImprint mamba mambaImprint phaseImprint broadPhase broad register \
    --rates .006 .012 .024 .048 --seeds 101 131 151 181 211
done
.venv/bin/python -m slate.study --fixture remap --arms register \
  --rates .006 .012 .024 .048 .096 .192 --seeds 101 131 151 181 211
.venv/bin/python -m slate.study --updates 64 --rates .012 --seeds 101 131 151 181 211 \
  --arms band bandImprint mambaImprint phaseImprint broad register registerNoTape registerPlain
```

Use the same fixture loop with the named ablations. Grammar and Echo
bridge, broad, broadPhase, broadNoTape, bridgeNeural and register-family
screens also checked .096; Remap registerPlain/Self/NoTape included .096.
Some dev sweeps ran separately from replication. For historical controls
use the wider round 2 grid. Study prints per-seed JSON and discards weights.

## Literal recall

`.venv/bin/python -m slate.recall` streams 262,144 IDs through untrained
tiny broad, one seed, 128 four-ID keys, random disjoint distractors and
64 overwritten values midway. Greedy top-1 and tape candidate counts
agreed: 0/128 with 128 slots per bank and ring 128; 108/128 (45 original,
63 latest) at 2^18 slots and 2^19 ring; 128/128 at proxy 2^22 and 2^21.
No incorrect candidates or hits after editing the last key ID or clearing
state. This checks literal retrieval with unusually clean keys, not learned
recall, paraphrases, independent prefixes or the full context gate.
