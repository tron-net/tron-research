# Slime-2B | Local-to-wide rereading

Design specification for Pinout Labs · **untrained hypothesis**. Optimize verified answers and held-out bits per byte per AWS dollar, subject to local memory. The candidate R is a dense decoder with four two-step attention operations. The safe fallback W makes one wide read at those sites. D is a conventional all-global control. Start with [stage A](ablations.md); no large run is justified by the arithmetic alone.

## 1. Architecture contract

| Property | R at target scale |
|---|---|
| Stack | 28 pre-norm residual decoder layers, d=2,560; layers 7, 14, 21, 28 are bridges (one-indexed). No experts, biases, dropout, encoder, convolutions, or time-recurrent state. |
| Mixing | 20 query, 4 KV heads, width 128, contiguous groups of 5. Scaled dot-product softmax, scale 1/√128; FP32 reductions. 24 local layers; each bridge does a local read then a wide read. |
| Windows | Causal, including self: last 1,024 positions local, last 16,384 wide, same document only. Maximum **training target** 32,768 total tokens including answer; initially qualify 2,048, then 4K/8K/16K/32K independently. |
| Positions | [RoPE](https://arxiv.org/abs/2104.09864) all head coordinates, base 10,000 on local-only layers, 500,000 on both reads of bridges. Adjacent coordinate pairs, angle `position / base^(2i/headDim)` for zero-based pair i. Reset at document start, never at ring wrap. Bases are design choices, not extrapolation guarantees. |
| Channel path | One SwiGLU per layer, hidden 6,912: `down(silu(gate(z)) ⊙ up(z))`. One learned RMSNorm gain per sublayer, ε=10⁻⁶, final RMSNorm, tied 32,768-row input/output. |
| Depth | 28 independent FFNs and KV maps, 32 attention reads. One additional pre-query norm per bridge, same Q and O matrices for its two passes. No recurrence between generated tokens except normal KV. Both passes always execute in R. |

For layer input X let `Z=normA(X)` and `K=rotate(Z·Wk), V=Z·Wv`. Define `read(U,w)` as GQA of `rotate(U·Wq)` over this **same** K,V with window w, followed by Wo. For ordinary layers `Y = X + read(Z,1024)`. For a bridge:

1. `H = X + read(Z,1024)`.
2. `Y = H + read(normB(H),16384)`.
3. In **every** layer return `Y + FFN(normF(Y))`.

Each read has its own softmax; nearby tokens may count twice. The second query depends on local context; far keys cannot see H in that layer. K,V are written once, not detached: accumulate gradients from both reads and through H. In prefill compute all local positions in parallel then all wide ones. In decode append only the current K,V once and read two suffixes. For chunked prefill, don't overwrite keys still needed by the first query of a chunk; attend over prior suffix + incoming chunk, then trim. Use per-document cumulative lengths and left window `w−1`, right 0. Test with a dense masked oracle; compare full, chunked and tokenwise logits at w−1, w, w+1 and after wrap, and perturb future tokens/other documents. Require unchanged earlier outputs and finite gradients, including both contributions to K,V.

**Novelty boundary.** [Memory networks](https://arxiv.org/abs/1503.08895), [MoR](https://arxiv.org/abs/2507.10524), [AsymLoop](https://arxiv.org/html/2610.28489) and [shared-memory looped decoders](https://arxiv.org/abs/2610.02383) already iterate queries or reuse caches. This is a proposed combination: *within* sparse bridge sites, identify a binding locally, then reuse the exact same bank with an expanded causal mask, without a second FFN, global encoder or second KV write. It is not a claim of first invention. The strongest null is that the preceding six local layers have already resolved the binding.

**Proposed training intervention: paired binding swaps.** Generate two well-typed examples with the same nearby alias and question, two distant definitions at equal depth, and exchanged return values. Both answers must pass independent checks. Put siblings in the same split, never the same attention segment. Half the groups instead change the *near* alias while holding distant values fixed. For a two-choice target with correct a and foil b define margin `m=log p(a|prefix)−log p(b|prefix)` over equal-token-length continuations. Measure the fraction of pairs with both margins positive, separately by distance and which end changed. Train on ordinary CE first; optional add `0.05·max(0,1−min(m1,m2))` averaged over pairs, with foil passes charged. Compare to unpaired CE with the same facts, positions and answer frequencies. A gain only on template clones, or no advantage against shuffled remote bindings, rejects the transfer hypothesis. Keep measured pairs disjoint from training generators by grammar and library.

**Controls.** D uses one unrestricted read per layer. W uses one 16,384 read instead of both bridge reads, same bridge RoPE. Both remove normB. For isolation compare W with slightly more training, R with `normB(X)` instead of `normB(H)` (equal traffic, no query refinement), and R with untied second Q/O (+52,428,800 parameters at target). Also compare a conventional full-block repeat with its own KV at the repeated depth. Do not switch R to W at inference without retraining. No speculative or exit gain appears in the budget.

## 2. Checked storage and arithmetic

All parameter counts below are unique scalars. Lookup uses the same matrix as logits. Parameters per layer excluding gains:

| Component | Formula | One | Across stack |
|---|---:|---:|---:|
| Q + O | 2 × 2,560² | 13,107,200 | 367,001,600 |
| K + V | 2 × 2,560 × 512 | 2,621,440 | 73,400,320 |
| Gate + up + down | 3 × 2,560 × 6,912 | 53,084,160 | 1,486,356,480 |
| Block matrices | sum of above | 68,812,800 | 1,926,758,400 |
| Tied vocabulary | 32,768 × 2,560 | — | 83,886,080 |
| RMS gains | (56 + 4 + 1) × 2,560 | — | 156,160 |
| **R** | matrices + vocab + gains | — | **2,010,800,640** |
| **D / W** | R − 4 × 2,560 | — | **2,010,790,400** |

MLPs alone store ~74%. R executes 2,010,644,480 + 4 × 13,107,200 = **2,063,073,280** matrix entries/token, not 32 whole layers. Excluding scalar ops, embedding gather and optimizer, for length S set `a(w)=m−m(m−1)/(2S)`, `m=min(w,S)` (mean causal keys including self). For **last-position decode** substitute m for a. Forward/token:

- D: `2·2,010,644,480 + 4d·28a(S)`.
- W: `2·2,010,644,480 + 4d·[24a(1024)+4a(16384)]`.
- R: `2·2,063,073,280 + 4d·[28a(1024)+4a(16384)]`.

QK and AV each cost 2d/key. Training ≈3× forward with full backprop, before recompute. Use length-weighted means for packed documents. Table is **GFLOP/token**, rounded, including logits for every position; prefill with last-only logits saves almost 0.168G/token on long inputs.

| S | D fwd / train | W fwd / train | R fwd / train | D / W / R decode |
|---:|---:|---:|---:|---:|
| 2,048 | 4.315 / 12.945 | 4.252 / 12.756 | 4.388 / 13.165 | 4.608 / 4.357 / 4.504 |
| 4,096 | 4.609 / 13.826 | 4.325 / 12.976 | 4.467 / 13.401 | 5.196 / 4.441 / 4.588 |
| 8,192 | 5.196 / 15.588 | 4.425 / 13.275 | 4.569 / 13.708 | 6.370 / 4.608 / 4.755 |
| 16,384 | 6.370 / 19.111 | 4.601 / 13.802 | 4.746 / 14.238 | 8.719 / 4.944 / 5.091 |
| 32,768 | 8.719 / 26.157 | 4.772 / 14.317 | 4.918 / 14.755 | 13.417 / 4.944 / 5.091 |

At 2K R must reach the same loss in ~3.1% fewer tokens than W, ~1.7% fewer than D to break even in FLOPs. Kernel overhead can raise that requirement. At 32K it saves ~44% vs D, but W still costs less. With both caps fixed prefill is O(S) asymptotically; below the wide cap the broad term is still quadratic. A 32K-old fact needs indirect transport. The structural reach upper bound is `1 + 24×1023 + 4×16383 = 90,085` positions (the second read uses original values, so don't add another window). This is not usable context.

### Sessions, not just weights

BF16 K+V is `2 × 4 × 128 × 2 = 2,048` bytes per cached layer-position. R/W retain `24 min(S,1024) + 4 min(S,16384)` positions; D retains `28S`. No extra recurrent matrix, per-loop history or convolution buffer. FP16 same size. Ideal int8 halves payload, **not** metadata or outlier storage.

| Context | D BF16 MiB | W/R BF16 MiB | W/R int8 payload MiB | R extra recurrent MiB |
|---:|---:|---:|---:|---:|
| 2K | 112 | 64 | 32 | 0 |
| 4K | 224 | 80 | 40 | 0 |
| 8K | 448 | 112 | 56 | 0 |
| 16K | 896 | 176 | 88 | 0 |
| 32K | 1,792 | 176 | 88 | 0 |
| 64K stress only | 3,584 | 176 | 88 | 0 |

Multiply by concurrent independent sessions; at 32K ×16, 2.75 GiB vs 28 GiB before pages. With a backend reserving full dense slots the saving can vanish. Count allocated pages, not just theoretical use.

**8 GB MacBook** (unknown chip): R weights BF16 ~3.75 GiB, Q8 at 1.1 bytes/weight ~2.06 GiB, grouped Q4 at 0.60 bytes/weight ~1.12 GiB including estimated overhead. At 8K Q4 + 0.109 GiB KV + assumed 1.0 GiB workspace + 3.5 GiB OS/apps ≈5.73 GiB. BF16 under the same assumptions ≈8.36 GiB: avoid. Start batch one, 512-token prefill chunks, last-only logits, 4K then 8K, measure peak RSS, Metal allocation and swap. Reject sustained swapping or >3.5 GiB model-process peak; reduce chunk size first. Don't load a draft or embedding index simultaneously by default. A larger address space is not proof of good recall.

**Serving estimates, not benchmarks.** For batch-one Q4 stream all executed weights (0.60 × 2.063B bytes) and each BF16 cache once plus the extra four 1K reads (8 MiB). At 2K/8K/32K this is 1.313/1.364/1.431 GB per output. Assume *effective* bandwidth 35–60 GB/s for a hypothetical Apple laptop, 90–150 for L4, 300–600 for RTX PRO. For orientation the [L4](https://www.nvidia.com/en-us/data-center/l4/) and [RTX PRO 6000 Server](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) list 300 and 1,597 GB/s peak. Divide assumed GB/s by bytes in decimal GB:

| Q4 output tok/s, traffic model | 2K | 8K | 32K | D at 32K |
|---|---:|---:|---:|---:|
| Mac scenario | 27–46 | 26–44 | 24–42 | 11–19 |
| AWS L4 | 69–114 | 66–110 | 63–105 | 29–49 |
| AWS RTX PRO | 228–457 | 220–440 | 210–419 | 97–194 |

These are bandwidth scenarios, not lower bounds. Launches, repeated GQA reads, sampling and dequantization may dominate. E.g. adding 3 ms serial overhead to 1.364/60 seconds lowers 44 to ~39 tok/s. At 8K R prefill costs ~37.4 TFLOP including all logits, ~1.87 s at an assumed 20 effective TFLOP/s; at 32K ~161 TFLOP or ~8.1 s. Measure cold and warm p50/p95 time to first token, inter-token latency and aggregate tokens/s at batch 1/4/16 with fixed 256 outputs, then uncapped-to-budget task completion. Compare W, D and R same runtime, precision, chunking and cache allocation. Porting order and speculation tests: [report](report.md).

## 3. From random initialization to a release candidate

**Tokenizer freeze.** Train a new deterministic byte BPE on a stratified train-only sample (target 256 MiB raw for pilot, freeze across all stages). Lossless UTF-8, no normalization, whitespace stripping, case folding or implicit prefix space. Split into newline, runs of horizontal whitespace, letter/mark/underscore runs, single decimal digits and remaining punctuation/symbol runs; retain every unmatched byte. Allow merges only within pieces. 256 bytes + 32,448 merges + 64 reserved IDs = 32,768. Reserve BOS, EOS, PAD, document, query, passage, mask, turn/role, reasoning and budget controls; literal control strings in untrusted text encode as bytes, only templates emit control IDs. Tokenizer, pre-splitter Unicode version, tie-breaking (lexicographic bytes), ID map and golden cases are versioned together. Validate round trips on code indentation, CRLF, emoji, combining marks, Hindi, mixed script, long numbers, malformed byte streams via byte API and adversarial delimiter strings. Screen 16K/32K/48K on equal held-out bytes and projected FLOPs/byte; do not silently change V after training or between products.

**Data contract.** AWS-side preparation only in a future approved run. Build a manifest of rights, dates, source hashes, domain, language, repo/fork or textbook family, filter scores and transformations. Only permissioned/open material with terms reviewed; keep attribution and deletion lineage. Exclude personal data, secrets, benchmark solutions and mirrors; freeze dev/test by family and time first. Normalize only a matching copy, exact-dedup and cluster MinHash candidates (verify ≥0.8 Jaccard on word 5-grams; tokenized code additionally compare normalized syntax); remove evaluation overlaps including distinctive 13-grams with manual boilerplate review. Apply the same checks to synthetic prompts and answers. Sample audits before tokenization. No pretense that a named public corpus is automatically cleared.

Initial token quotas: 40% explanatory prose, 30% permissive code/tests/docs, 15% worked math/science, 10% general and multilingual including Hindi/English, 5% locally checkable generated tasks (procedural arithmetic, alias tracing, small programs). Within each real stratum score coherence, extraction noise, boilerplate and explanatory density; code uses parseability, tests and meaningful docs. Sample 80% from top half and 20% uniformly from remainder, no repeated family more than twice without review. Compare to uniform after mandatory safety/rights/dedup. If supply is short, reduce D or publish the actual repeats. No bulk teacher generation assumed. Pack best-fit variable-length documents; never train across an artificial split or score EOS→BOS. Treat related files as a single declared unit. Report bytes and scored labels as well as positions.

**Optimization defaults (proposed, not tuned).** Initialize matrices iid normal σ=0.02, Wo and down σ=0.02/√(2L+B) where B is extra reads; RMS gains one. Scale input lookup by √d, logits use unscaled tied matrix; inspect initial logit RMS and copy bias. BF16 mixed precision, FP32 master/Adam moments, FP32 softmax/normalization reductions, fused chunked CE, clip global grad norm 1.0. AdamW β=(0.9,0.95), ε=10⁻⁸, decay 0.1 on hidden matrices only. Trial peak LR 6e−4 / 4e−4 / 2.5e−4 for 100M / 352M / 2B. Warm linearly for 2% of tokens, flat to 80%, cosine to 10% of peak by end. Separate short LR checks at 0.5×/1×/2× when scaling; reject persistent spikes, nonfinite states or anomalous update RMS. No automatic transfer across changed depths. Retain pre-decay checkpoint for extensions instead of appending to a nearly zero LR.

Use 65,536 / 131,072 / 262,144 non-pad positions per optimizer update respectively, accumulate loss sums normalized by actual valid labels. Start with 1×2K microbatches and grow within 85% measured device capacity. At 2B, BF16 weights + gradients and FP32 master + two moments = 16 bytes/parameter ≈30.0 GiB; even without activations L4 cannot fit this recipe. Use one G7e 96 GB GPU, activation checkpoint by layer as needed (full rematerialization adds roughly one forward), tiled attention and small logit chunks. A saved BF16 layer boundary at 32K costs 160 MiB, ~4.4 GiB across 28; a full FP32 vocabulary logit tensor would be 4 GiB. Preflight longest batch; shorten if it doesn't fit. Throughput gates include recomputation.

**Scale gates.** At 100M test D, W, R and filtering from scratch, then replicate and stress long recall. At 352M compare the survivor against its strongest simple control on 4B positions each. Reserve 2B for a separate decision: an 8B-token pilot (only ~4 tokens/parameter) or a funded 40B reference (~20). Neither inherits proxy weights. Price and run order in [ablations](ablations.md). Branch [Slime Embedding](embedding.md) from the lab's own pre-instruction checkpoint, not a teacher.

**Target curriculum by consumed positions:** 80% 2K, 10% 4K, 6% 8K, 3% 16K, 1% 32K. Use 2K exclusively for the first 78%, then interleave the remaining 2 percentage points of short replay throughout the last 22% while increasing the maximum length. Keep authentic multi-file and multi-section dependencies, plus held-out-distance probes, not just packed short samples. Weighted R training ≈13.27 GFLOP/token, ~1.06×10²⁰ or 5.31×10²⁰ for 8B or 40B. Only 80M positions at 32K in the pilot (~2,440 sequences); qualify each length on real recall. Keep rotary frequencies fixed initially; if the 8→16K step fails, test [YaRN](https://arxiv.org/abs/2309.00071) on bridges against additional fixed-base continuation at equal cost in a separately priced experiment. Do not promise 64K or inherited 262K. If a length fails, redirect later tokens to the last verified mixture.

**Price of the design decision.** For that same length mix, D averages ~13.51G and W ~12.86G training FLOPs per token. Thus R is close to compute-neutral vs D over the entire run; the hypothesis is better retrieval per stored byte. On the [ledger](ablations.md) assumption of 24M positions/productive G7e hour and a 20% time reserve, 1B positions cost 50 GPU-hours ($125 before fixed overhead). Confirm a weighted rate by measuring time for each length and **averaging seconds per position**, not tokens/s. A slower bridge kernel can easily reverse the theoretical saving.

**Post-training gate.** Only after pretraining and contamination audit: use the separately costed small SFT trial, not an unpriced RL phase. Mix 70% concise direct and 30% bounded worked examples with verified final answer, explicit mode/budget tags and EOS. Train on assistant spans, peak 1e−5, 5% warmup then cosine, one pass. Include corrections from repetitive prefixes to short final answers; don't imitate unfinished traces. Default direct. Reserve 128 answer tokens, close reasoning at budget in a separate guarded arm, compare unguarded behavior. Hold out task families; report the two protocols in [report](report.md), explicit cap (initially 512 direct/2,048 worked within context), strict parsing, task accuracy, completion and quantization regressions. If SFT hurts direct completion or task quality, release only a labeled base experiment. No claim of parity with J4-B.
