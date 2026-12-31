# Tron v3 • Round 13 design

This is the target for integration. Commit 4e89b24 already runs a combined prototype. The new contracts isolate its mechanisms for independent tests. Keep its Settings, forward signature, tied head, plane state, four memory read channels and checkpoint keys. Replace the combined internals only after parallel development. No R13 performance has been measured.

```mermaid
flowchart TD
    I[Ordered token IDs] --> E[BPE embedding] --> P[First recurrent planes]
    P --> F[Project features and lagged cues]
    F --> D[Corrective rows]
    F --> M[Eligibility and local weights]
    R[Observed reward or latent error] --> M
    F --> A[Admit and retrieve episodes]
    A -->|prior records at boundaries| S[Protected slow replay]
    D & A & M & S --> X[Concatenate four prior reads and project]
    P --> X
    X --> L[Four logic groups]
    L --> T[Gather active sites and route extra ticks]
    T --> W[Competitive broadcast residual]
    W --> Q[Remaining planes] --> O[Tied token logits]
    U[Private detached lane state] --> P & F & D & A & M & S & Q
    P & F & D & A & M & S & Q --> V[Next private state]
    V -->|next chunk or restored session| U
```

## Evidence and scope

The [CPU record](runs/slate-v4/discovery-cpu.json) and [audit](mindbench/theory12.md) motivate preserving switch tracking first, then testing private state and conflicting bindings. R12 noisy twins distinguish recurrent state from a truncated input window. Roughly 49% revised binding accuracy in the additive arm motivates training on corrections and separating stale errors from collateral damage. Clearing R11 columns had little effect. Require interventions as well as activity counters. The historical web/chat BPB gaps (1.336/0.866 vs 1.305/0.819) and 104 vs 51 minutes make language quality and elapsed time joint outcomes.

Section numbers below refer to TRON v2 unless labeled otherwise. The original and v0 node and pulse designs, beta node registry and v1 processing, logic and memory clusters motivate the separation. No private implementation or paper assets ship.

|Path and source|Implementation and deliberate limit|Hypothesis and falsifiable measure|
|---|---|---|
|Input and output §§12.1–2, 15–16|R11 BPE, recurrent residual planes and tied logits keep the language control comparable. Train by shifted CE with masked chat targets, gradient clipping and a ponder term.|Measure held web and reply BPB, perplexity, exact recall including stop at four gaps and unselected samples.|
|Registers and logic §§4.3–5, 5.1–5, 17, original §§3.1–6, v0 §§3.1–4|Keep scanned gated registers, one lag, grid neighbors and shared grouped logic. Fixed geometry makes batches tractable. No general event queue or arbitrary node functions.|Expect durable event state. Score clean/noisy switches, twins, reset, register cut and logic bypass.|
|Delta §6|Normalized one-hot addresses give an exact diagonal affine scan. A convex correction and leak bound each value row. Sixteen addresses trade collision risk for speed.|Expect fewer stale answers. Compare additive and disabled variants on revisions, untouched keys and 64–1024 tick recall.|
|Episodes §§7.1–4, original §3.8|Gate on learned salience, novelty and surprise. Evict by address collision, keep a snapshot of the preceding admission and retrieve by similarity and age. No dynamic allocation, global merging or unbounded chain.|Expect stronger delayed recall. Count occupancy, collisions and admissions, measure long-gap accuracy and link removal effect.|
|Eligibility §§8.1–3, 11.1|A diagonal trace and bounded reward or forecast-error update fit a parallel scan. The forecast receives a next-feature loss. No action simulator or learned critic.|Expect faster reversal. Compare positive, shuffled and absent feedback, delayed return and trials to recover.|
|Consolidation §§9, 14.1–4|At internal pauses replay one salient prior record into protected private slow rows. This is offline relative to input updates, with no repeated dataset batches. Local distillation avoids shared optimizer changes or storing raw histories. No full generative sleep cycle.|Expect less A loss after B. Measure replay counts, slow movement, A retention after fast reset, sleep off and protection off.|
|Adaptive ticks §§16.4, 15.4|Route a fixed extra budget to deepen selected sites or process fresh sites. Serial depth varies by input. Price repeat depth with a differentiable proxy. Total training visits stay predictable.|Measure actual repeated visits, depth distribution, CE and time against one pass and forced repeats. No claim of token-level FLOP savings from redistribution.|
|Event sparsity §§4.5, 5.5, 15.4, 20|Compact top scoring sites before the shared MLP, leaving idle sites untouched. Static capacity avoids device synchronization. Planes still run.|Compare dense routing, active fractions, executed MACs, median/p95 latency, state bytes and peak allocation at varying idle fractions. Time and operation counts are energy proxies only.|
|Workspace §10|Competitive site pooling conditions the existing residual MLP. Instant broadcast avoids another recurrent dependency.|Test delayed mixed-cue accuracy and BPB with broadcast disabled.|
|Profiles §§3.1–2, 23|One versioned local snapshot per checkpoint and user. Single writer, explicit deletion, no shared personalized weights. Storage scales with users.|Require reload equivalence and zero cross-lane contamination. Compare correct, swapped and deleted profiles on conflicting histories.|
|Optimization §§15.5, 16, 18–19, 22|All-on training after a short independent screen. Freeze topology to bound memory and isolate contribution.|Log finite gradients, update norms, write rates, utilization, per-switch deltas and throughput. Reject inactive required paths.|

Defer §13 rewiring, §11.2–3 self-model and drives, §12.3 extra modalities and §14 compression. They need separate supervision, stability tests or dynamic storage outside the single L4 budget. No semantic meaning is assigned to learned addresses. Only fixed slots and stream state survive, with no attention over token history in Tron.

## Evaluation boundary

Use identical ordered R11 web then chat batches once, with private memory active within each window. Reset unrelated lanes. Count six FLOPs per training matrix MAC with actual shared calls and triangular control attention. Scans and pointwise work still cost time. Current full shape (8193 vocabulary, 512 width, eight layers) gives 37,773,960 parameters and 228,092,928 estimated FLOPs/token locally. Recount at integration. Respect the 6.2418e16 total, reconcile rounded stage figures against the exact control ledger and publish residuals and matched-token views. Use checkpoint-specific ablations separately from small retrained arms. Report frozen full-model probes separately from learned synthetic specialists. A window-limited control failure is evidence about that control. Report uncertainty, failed tasks, dataset drift and missing matches explicitly. No claim of general impossibility follows.
