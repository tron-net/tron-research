# Slate: the current-ID shortcut

The original L4 JSONL (step 1) reports **17.991 LM + 0.438 auxiliary**, zero
literal hits and 1.36% accepted semantic reads. The LM number is already
separate. Reproduce the following on one CPU thread with
`.venv/bin/python -m slate.diagnose` (FP32, weights seed 17).

On 64 independent proxy targets (ID seed 71), the old decoder assigns
**99.951% mean probability to the input ID**. The local field and residual
both preserve the input direction. For RMS-normalized activity y, the tied
row U[i] has norm near one, so its logit is about √512 × cos(y,U[i]).
Unrelated rows have SD about one. In a separate layer trace (seed 17,
IDs drawn immediately after legacy initialization), the mean self logit
was 19.81 after plane one and 18.06 after eight, despite bounded spins
and final energy −1.53. This is alignment, not exploding settlement.

Keep the dictionary tied, but predict through an independent learned
channel map, SD 0.35/√D. Its initial unrelated-logit variance is about
0.1225, predicting ~0.061 extra nats above ln(16384)=9.704. Apply the
same map to both controls. Self probability falls to 0.0058%. Changing
only the map fixes initial NLL; changing only auxiliary weights cannot.
On the identical proxy IDs, unit-scale mixing (`readoutStd=1`) gives
10.236, the old head with reduced auxiliary weights still gives 18.011,
and switching off all auxiliaries with the new head gives 9.775.

Weighted contributions, nats per ID (rounded):

| Case | LM | route | query | key | align | recon | confidence | next route |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| proxy old |18.011|.01040|.00119|.00446|.35404|.00814|.00759|.04297|
| proxy fixed |9.775|.01040|.00012|.00045|.03540|.00081|.00759|.04297|
| tiny fixed 0 |5.938|.01167|.00012|.00014|.00789|.00082|.00915|.01426|
| tiny fixed 8 |5.837|.01174|.00012|.00014|.00754|.00082|.00898|.01385|
| tiny fixed 32 |5.536|.01166|.00012|.00015|.00657|.00082|.00854|.01348|

Tiny repeatedly fits one generated 192-byte record, BOS shifted once,
ByteRent round-trip checked, fresh state per update. Legacy goes
6.380 → 5.866. With the map alone, initial auxiliary/LM lexical gradient
norms were .114/.527; reducing weak semantic supervision from .1 to .01
gives .012/.527. This is a conservative gradient budget, **not** a measured
quality win (map alone 5.533 at step 32). No tokenizer change justified.

No proxy synthetic hits; disabling both stores gives the same 9.775.
Tiny initially accepts 22.6% of positions vs 38.7% occupied; no literal
matches. Without stores it reaches 5.534. One reciprocal sweep gives
9.788 proxy and 5.542 tiny final; keep two by default. The existing
read-before-write, cue check and conditional copy are retained. These
checks establish neither recall nor generalization. `Config` switches:
`readout=False`, `readoutStd`, `semanticWeight=.1`, `auxScale=0`,
`literal=False`, `semantic=False`, `sweeps=1`. The first and third together
restore the old head and objective.
