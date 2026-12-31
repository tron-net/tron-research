> This model is now called **Slate**.

# Slime TRON–Flux | specification 2

**Build the 45.47M proxy first.** Flux predicts the next token by settling a graph, not by reading a sequence of keys and applying a feed-forward network. A temporal trace changes the *interaction* between each pair of connected channels. A switch chooses a graph; another pass through that same graph can refine a decision without advancing its clocks. This is a hypothesis, not a measured speedup or a trained model.

Native here means the same causal program, state layout, tokenizer and parameters ingest **262,144 and 1,048,576 LM tokens** continuously, without position interpolation, window resets, external search, prompt summaries supplied by a user or a quadratic pass. There is no maximum position embedding. Training includes unbroken streams at both sizes, with limited gradient horizons. Call a length **effective** only after the [long-context gates](ablations_v2.md); there is currently no certified effective length. All parameters, vocabulary, address maps and optimizer state start from scratch. No pretrained initializer, teacher or synthetic teacher output in LM training.

## 1. State and execution order

Use real tensors unless noted. Omit common leading batch and time axes `[N,T]` below. A stream has its own state. Set `V=16,384`, `K=6`, `D=width`, `L=planes`, `b=nodes per shore`, `G=D/(2b)`, `E=graph choices per plane`, `R=full sweeps` (default 2). All sizes use the same episode format. Parameters are independent between planes but **tied across all sweeps** of a plane. No learned position, normalization gains or omitted biases.

1. On observing ID `i_t`, take `x = U[i_t]`, `U[V,D]` tied to output. Update the literal dictionary with the newly observed successor. Never ingest `i_(t+1)` before predicting it.
2. In planes `ℓ=0…L−1` apply §2. At the boundary **after** plane `L/2−1`, do the single semantic transaction in §3; it changes the input of the next plane. A parallel pass works plane by plane over time; online inference works token by token over planes.
3. Set `y = rms(x_final)` where `rms(x)=x/√(mean(x²)+10⁻⁶)`. Produce `p₀=softmax(Uy)` over V and mix with the literal successor distribution. Only vocabulary normalization, fixed learned clock mixing and training auxiliaries use softmax. No normalized read over earlier tokens, memory records or channel pairs.
4. On document, user or reset boundary, clear **all** carries, slots, partial groups and token tails; do not merely mask loss. Preserve state across compute tiles of the *same* document. A checkpoint includes slot validity, partial aggregate, tail and clock phase. No online change to slow weights. No passive retention between requests.

## 2. A plane

### Write content once; read the preceding trace

Plane parameters: `W[D,D]`, `β[K,D]`, `λ[K,D]`, router `C[E,D]`, two bond banks `A,B[E,G,b,b]`. Incoming `x_t[D]`. Per-stream state `S[K,D]` FP32, initially zero. With broadcasting over `k`:

```text
u_t = rms(x_t)                                  [D]
v_t = tanh(W u_t)                               [D]
r = 2^−(0,3,7,11,15,19)                         [K]
w_t = r[:,None] ⊙ sigmoid(u_t[None,:] + β)       [K,D]
m_t = sum_k softmax_k(λ) ⊙ S_(t−1)              [D]
S_t = S_(t−1) + w_t ⊙ (v_t[None,:] − S_(t−1))    [K,D]
```

The gate, target and error play the roles of local plasticity rate, payload and corrective signal. This is an exact diagonal preconditioned step on `½‖S−broadcast(v)‖²`, holding the target fixed. Each write remains in the convex hull of old and new values; `|m|≤1` from a zero start in exact arithmetic. There is a dense content projection, **no** expansion/nonlinearity/down-projection path. Content goes to future tokens; the local nonlinear work is the graph below. A hard spike surrogate isn't needed here.

With `a=1−w, c=w⊙v`, consecutive transitions compose as

```text
(a₂,c₂) ∘ (a₁,c₁) = (a₂⊙a₁, c₂ + a₂⊙c₁).
```

It is associative by substitution. Pair neighbors, recursively scan the pairs, then fill intervening entries from their left prefixes. Work obeys `F(T)=F(⌊T/2⌋)+O(TKD)`, span `O(log T)` at fixed width. Shift inclusive results by one for `m`. In production do the same over bounded tiles with a scan of summaries or serial tile carries. Reverse mode uses the reversed affine adjoint; e.g. for total gradient `g_t` into `S_t`, pass `(1−w_t)⊙g_t` to the preceding state plus its direct read gradient. Keep FP32 even for W4 inference: `1−2⁻²⁰` rounds to one in BF16. Accumulate small updates as deltas online; compare long scans against FP64 and log route flips, since floating-point composition is not strictly associative. If a learned gate falls below FP32 resolution, raise its floor or use compensated tile summaries **and retest both paths**.

### The proposed synaptic law

Compute `f=u+m`, `l=Cf [E]`, `e=argmax(l)` with lowest-index ties, `g=sigmoid(l_e)` scalar. Select one **whole** graph. Circularly roll `f,m` by `0` on even planes and `⌊b/2⌋` on odd ones, then reshape each to `[G,2,b]`. The alternating grouping joins neighboring tiles; W and the router already communicate globally. Groups update in parallel. Write a pair of reals as a complex number only for notation. Each group has left and right fields `h=1+i f`, shape `[2,b]` complex, traces `m^L,m^R[b]`, and effective directed couplings

```text
J_ij = g [ A_(e,group,i,j) + i B_(e,group,i,j) (m^L_i − m^R_j) ].
```

The return coupling is `Jᴴ`. Equal traces leave the static law alone; exchanging their order reverses the quadrature (90°) component. A common shift cancels **in this term**, not in the anchor or switch. For example with `A=0, B=1, g=.5`, traces `.6,−.2` and source `(1,0)`, the message is `(0,.4)`; if both traces are `.6` it is zero. Two vectors of fast state change an entire matrix without storing a new matrix. This is constrained plasticity, not `b²` independent fast degrees of freedom: the raw difference matrix has rank at most two before elementwise multiplication by B. It has no inherently preferred symbolic interpretation.

### What replaces an MLP: reciprocal settlement

Each node is a two-real-component pulse inside the unit disk. Use `δ=.25` and `P(q)=q/√(δ²+|q|²)` elementwise. For one group minimize over `z_L,z_R∈ℂᵇ`, each component of modulus at most one:

```text
𝓔 = −Re(h_Lᴴ z_L + h_Rᴴ z_R + z_Lᴴ J z_R)
     −δ ∑_(shore,j) √(1 − |z_shore,j|²).

z_L⁰=P(h_L), z_R⁰=P(h_R)
for s=1…R:
    z_Lˢ = P(h_L + J z_R^(s−1))
    z_Rˢ = P(h_R + Jᴴ z_Lˢ)
x_out = x + unrollPermutation(flatten(Im zᴿ))/√L            [D]
```

For fixed opposite shore, each node maximizes `(Re q, Im q, δ)·(Re z, Im z, √(1−|z|²))` on the upper unit hemisphere. Alignment gives P exactly; updating disjoint nodes simultaneously is legal. Each half-step therefore cannot raise this **frozen** energy. A simultaneous two-shore update need not have that property. There is no claim of a global optimum, that lower energy means lower NLL, or that the full network is contractive. `‖DP‖₂≤1/δ=4`; a loose bound for one right-to-right sweep is `(‖J‖₂/δ)²`. A large field can saturate, and even descending energy can coexist with exploding unrolled gradients. Use capped depth, monitor pulse lengths, gradient norms and per-sweep NLL, and abort on nonfinite values.

This is not an FFN expert hidden behind a router. Neither shore expands the token into hidden features and projects it back. The same edges impose reciprocal constraints, both shores survive, and **the sign and strength of a cross-component force depend on two endpoints' histories**. Like any fixed finite unroll it can be represented by a computation graph; novelty is a testable inductive bias, not a claim of greater universal expressiveness.

### Differentiation and depth policy

Train through all executed sweeps. The discrete selection has zero derivative almost everywhere; the selected logit still gets task gradient via `g`. Add the soft load surrogate in §5 to reach unselected logits. Do not pretend this gives the derivative of a counterfactual route. Use lossless grouping (no dropped tokens, even when one route gets an entire batch); measure expert starvation. Fixed R=2 is the reproducibility target. For adaptive runs sample training caps 1/2/4 with probabilities .2/.6/.2 per sequence, then calibrate a causal exit: stop after a sweep if `mean(|zˢ−z^(s−1)|²) < τ_ℓ`, else continue to 4. Choose thresholds on held-out prefixes under an exit-regret budget. Compact active tokens by graph and sweep. Never rank against future positions. A stopped token still updates **every** plane's temporal state once. Additional local sweeps cannot age its own trace; they *can* change writes in higher planes. Test that distinction.

## 3. Two kinds of episodic column

These are pieces of the proposed LM, not part of the minimal CPU plane. Neither reads a list of past vectors with attention. Both are bounded explicitly; state is provisioned per independent stream.

**Literal successor.** Keep the last four uint16 IDs. At time t≥5 store `i_t` under the preceding four IDs in both direct-mapped banks. Then look up the four ending at t (skip incomplete keys). Each bank has `2²²` records of 16 bytes: full four-ID tag, uint16 successor, valid byte, padding. Use independent fixed tabulation maps, e.g. XOR four table entries indexed by position and ID, mask to 22 bits, with disjoint seeded tables per bank; 0.5 MiB of shared uint32 constants fits in runtime allowance. Compare the *full* tag; a collision becomes a miss, not another key's continuation. Latest write wins; matching copies necessarily agree. For a hit `j`, `c=sigmoid(aᵀ y+c₀)` with `a[D],c₀[1]`; output `(1−c)p₀+c·onehot(j)`; force `c=0` on misses. Compute loss with log-add-exp. A repeated prefix can have many true continuations. A tag match doesn't make the continuation correct. This path can copy one symbol at a time through an uninterrupted matching span. Always measure free-running span accuracy too.

**Semantic column.** At the middle boundary define `p_t=rms(x_t) [D]` before injecting any read. Maintain a running FP32 sum of p over groups of 16 consecutive positions. Parameters `Q,H[2,512,D]`, `F[128,D]`. For each of two independent halves take `argmax(Q_j p_t)`; their base-512 pair directly indexes one of `512²` FP16 128-vectors plus a valid bit. Read before writing. On hit, add

```text
x_t ← x_t + (∏_j sigmoid(max(Q_j p_t))) Fᵀ record / √L.
```

On every 16th token form `d=rms(sum/16) [D]`, write `tanh(Fd)` at the pair `argmax(H_j d)` and clear the sum. A miss contributes zero. H starts as a copy of freshly random Q and then trains independently. F is tied, not a within-token bottleneck: its two uses occur on opposite sides of a delayed store. Traces make a summary contextual but averaging can lose order. Train address consistency explicitly (§5), since hard writes cannot learn destination by ordinary payload gradients. Unlike a tagged literal miss, a **semantic alias silently returns a wrong vector**. Space occupied, false hits on unrelated queries and success on paraphrases all matter.

**Parallel transactions.** In a tile generate addresses from just the pre-read boundary (or token IDs). For each bank, stable radix-group events by `(stream,slot)` retaining chronological order, with the specified within-time tie order. Segmented prefix-last-write returns the most recent allowed predecessor to each read; take the incoming table entry if absent. For literal reads check the tag *after* locating that last slot write. Commit only the last write per touched slot. Parallel backward scatter-adds read gradients into the matched value producer if inside the unroll; outside values are constants. There are no same-plane reads feeding later addresses in this pass. Cost is linear in tile length for fixed-width radix keys, `O(T log T)` even with comparison sorting over the whole prefix. Never clear the entire table per tile. In batch-one decoding, direct indexing takes constant work. Boundary resets can use zeroing, touched lists within scratch, or stream-isolated pages with charged metadata.

### Recall budget, not a guarantee

If n arbitrary symbols from an alphabet V must be recoverable at any requested position, the state must distinguish `Vⁿ` assignments, hence needs at least `n log₂ V` bits. At 1,048,576 independent 14-bit IDs that's 1.75 MiB just for the raw information. Our larger fixed tables could hold that many bits; what matters here is **addressability**, not a claim that information theory forbids success at this particular length. No fixed finite state solves the problem at unbounded length.

For a lane, the direct coefficient of `v_t` after n subsequent writes is `w_t ∏(1−w_j)`. At nominal slow rate `2⁻²⁰`, the product is .779 at 256K and .368 at 1M, but the initial coefficient is only .000000954. Slow drift is not random-access memory. Under independent uniform unrelated overwrites, a slot survives n intervening writes with `p=(1−1/M)^n`. For two independently addressed literal banks, either survives with `1−(1−p)²`. These are *conditional survival* estimates, **not** expected task accuracy:

| distance | one literal bank | either bank | same semantic slot, n/16 writes |
|---:|---:|---:|---:|
| 262,144 | 93.94% | 99.63% | 93.94% |
| 1,048,576 | 77.88% | 95.11% | 77.88% |

Repeated keys, nonuniform codes, correlated maps and changes in learned routing invalidate the independent model. Even 95% per step would give only `0.95¹⁶≈44%` over 16 independent required hits. Diagnose: a correct address but poor survival calls for more slots or a smaller write rate; good survival and poor address agreement calls for better supervision; good retrieval but poor use calls for a readout change. First test an extra replica versus an equal-byte smaller payload and versus no memory. If only literal copying succeeds, **do not label the model a 256K semantic reader**.

## 4. Slime tokenizer: byte rent

Train this dictionary ourselves on a stratified **training-only** byte sample. No imported merges, lexical weights, normalization or loss of spaces, case, code indentation or malformed UTF-8. IDs 0…255 are literal bytes, 256…271 reserved out-of-band controls (including BOS, EOS, reset, query, document); 16,112 learned byte strings. Escape literal control spellings by treating them as bytes. Input labels cannot manufacture control IDs.

1. Partition each document into independent 256-byte frames counted from byte zero, with a final short frame. No emitted frame markers. Start with the singletons and the top 131,072 distinct 2…24-byte substrings by `occurrences·(length−1)` inside frames, lexicographic ties. Stream approximate counts, then recount the shortlist exactly. Sample equal byte mass across declared language/code strata for dictionary fitting. Reject a sample too small to fill the dictionary.
2. Initialize unigram probabilities from counts plus 0.5. For each trial rent `ρ∈{0,.5,1,2}` bits per step, use a trie and dynamic programming: `cost[j]=min_s(cost[j−|s|]−log₂ p_s+ρ)` for matching suffixes, `cost[0]=0`. Break ties by longer final piece then byte order. Refit on Viterbi counts plus 0.5. Estimate deletion penalty by retokenizing each used piece in isolation without itself, multiplying its extra cost by its count. Drop the bottom 20% of removable pieces per round, clipping the last drop to the target. Never delete a singleton. Do two final refits, assign IDs by byte order and freeze the manifest, tables and tie rules.
3. Choose rent by **held-out LM bits/byte at equal training cost**, not dictionary likelihood or tokens/second alone. Report per-script bytes/token, BPB, round trips, p99 frame latency, peak trie memory and decoded bytes/second. At equal forward cost per ID, raising bytes/ID from 3 to 4 saves 25% of steps, an example, not a forecast. Price the vocabulary head too.

Offline segmentation sees at most the current frame. The LM factorization is causal **over emitted IDs**, not a byte-by-byte streaming probability oracle. Freeze completed prompt IDs; finalize a partial frame at a user turn, use the same boundary in training, never resegment committed generation. Decode by concatenation; alternative generated segmentations can yield the same bytes. Report canonical-path NLL/bytes (upper bound on marginal byte-string code length under compatible termination), not exact marginal likelihood. For a byte-prefix test encode prompt and answer separately to avoid leakage. Compare independent byte BPE, raw bytes, and only then a latent-clock variant: accumulate cheap byte states, close after a causal byte predictor exceeds a validation threshold or at 16 bytes, expose only **completed** groups to a slower stack, and decode the current group from past slow state plus the byte recurrence. Charge boundary predictor, decoder and changed clock rates. This variant is not counted in the base model.

## 5. Training from random weights

`U` normal std `1/√D`, `W,C` uniform within `±1/√D`, `A,B` normal std `1/√b`, β and λ zero, `Q,F` normal std `1/√D`, `H=Q` at initialization only, copy vector zero, bias −3. No warm start from other models. The following coefficients are initial experiment settings, not fitted results.

```text
loss = mean[−ln p(i_(t+1))] + .01 balance + .1 address + .1 future
balance = mean over planes of E ∑_e stopgrad(freq_e) mean_tokens softmax(l)_e
```

Exclude pads and cross-document targets. `freq` is the fraction dispatched to that route. Loss statistics can aggregate a training minibatch; they never feed the current forward routing. `address`: on annotated earlier 16-token span / later query pairs, sum cross-entropies of each query half against the stopped paired write argmax **and vice versa**, averaged over halves and directions. Add `.01` times the analogous 512-way balance per half per role. Generate pairs by held-out-template key definitions, later references, heading/body and paraphrase pairs from licensed linked records; include unrelated distractors and shuffled negatives in the task, with no address label for unmatched queries. Bootstrap with aligned spans and queries sharing lexical cues; log code entropy, especially **joint** occupancy. Balancing marginals alone does not prevent diagonal collapse. Payload gradients flow through selected values, not discrete indices. Without paired supervision set the alignment term to zero. If it collapses, remove the semantic store rather than treating arbitrary reads as recall.

`future` is optional and off for base counts. On a uniformly sampled eighth of valid positions, predict `i_(t+2)` with `softmax(U rms(H₂ y))`, fresh `H₂[D,D]`, and average CE over that sample. No future token enters a hidden state. Extra parameters `D²`; expected extra forward `(2D²+2VD+5V)/8` = 2.17/4.47/9.45 MFLOPs for proxy/small/large. Include the head in all matched counts when enabled. Start AdamW at peak `3e−4` for proxy, `(β₁,β₂)=(.9,.95)`, weight decay .1 except biases and clock logits, 3% warmup then cosine to 10%, global norm clip 1. Tune symmetrically. Use BF16 compute, FP32 reductions, master weights and moments. Accumulate 8,192 scored positions per update initially.

| fraction of training IDs | stream distribution and purpose |
|---|---|
| first 55% | 2K–8K coherent documents, route and scan warmup. Start R=1 for first 5%, then two. |
| next 25% | 8K–64K; enable annotated binding pairs and conflicting updates, inject held-out-style tasks with disjoint generators. |
| next 15% | 64K–262,144; vary target position, train retrieval and no-answer behavior. |
| last 5% | continuous 262,144–1,048,576 streams with short replay; reserve at least one full 1M stream in qualifying runs. |

This is a **scale-run** allocation; tiny screens don't earn a length claim. Starting byte mix 45% licensed/deduplicated prose, 20% permitted source and technical docs, 15% multilingual material including Hindi, 10% structured math/tables, 10% procedurally generated binding/tracing. Record origin, rights, language and document family; filter secrets and personal data, deduplicate across all splits, quarantine benchmarks and split repositories/books before tokenizer fitting. No joining unrelated documents as if they shared history. Mark synthetic long streams separately. Stream training shards on future approved compute only.

Use truncated BPTT tiles of 2,048 initially. Carry state, detach at tile boundaries; keep weights fixed during each gradient-accumulation group. State from a prior optimizer step is stale: log drift against prefix replay, freeze weights across selected long audit streams, and re-encode sampled source spans with gradients for the address loss. Short paired tasks with in-tile writes train F; detached long reads alone cannot train the historical writer. Report actual horizon, source-replay FLOPs, loss vs distance and exact reset policy. Periodically run full-prefix teacher-forced evaluation with fixed weights. These are limitations of credit assignment, not sliding-window inference.

## 6. Accounting: unique, touched, multiplied

Run `python3 prototype/ledger.py` from the root. Counts are scalar weights, not bytes. `tests` use PyTorch meta shapes to check all plane counts without allocating full models.

| quantity | proxy | small | large |
|---|---:|---:|---:|
| D / L / b / G / E | 512 / 8 / 128 / 2 / 64 | 1,024 / 16 / 256 / 2 / 88 | 2,048 / 24 / 256 / 4 / 148 |
| tied lexical VD | 8,388,608 | 16,777,216 | 33,554,432 |
| write LD² | 2,097,152 | 16,777,216 | 100,663,296 |
| gates and mixing 2LKD | 49,152 | 196,608 | 589,824 |
| switches LED | 262,144 | 1,441,792 | 7,274,496 |
| laws 2LEGb² = LEDb | 33,554,432 | 369,098,752 | 1,862,270,976 |
| address 4·512D | 1,048,576 | 2,097,152 | 4,194,304 |
| tied payload 128D | 65,536 | 131,072 | 262,144 |
| copy D+1 | 513 | 1,025 | 2,049 |
| **total P** | **45,466,113** | **406,520,833** | **2,008,811,521** |
| active upper bound P−L(E−1)Db per ID | 12,435,969 | 41,616,385 | 159,123,457 |

**The trap:** 91% of the small model is in the graph bank. It isn't equivalent to 406M dense reasoning parameters. With Uₛ independent uniformly routed tokens, expected laws visited per plane are `E(1−(1−1/E)^Uₛ)`: at 8,192 tokens essentially **all**. Even if only selected laws participate per token, ordinary AdamW walks all weights. Counting only active weights per *optimizer step* would be incorrect.

For a genuinely smaller step, test **rotating catalogs** separately: for the middle 60% of updates use a seeded permutation per plane per four-step cycle, expose only one disjoint quarter per update, mask the other logits, normalize balance over eligible choices and group all microbatches of the step under that mask. Store laws as contiguous pages; allocate gradients only for active pages, advance per-page Adam time and decay only on visitation. This changes the optimizer; zero-filled dense grads do not implement it. Full routing during first/last 20% and evaluation. Upper step touches `P−.75LEDb` = 20,300,289 / 129,696,769 / 612,108,289 including nonbank weights; mean over schedule `P−.45LEDb`. Fewer page updates and larger grouped GEMMs, **not** fewer bond MACs per ID. Reject on routing shift or no end-to-end savings. Base tables assume full routing.

### Work per position

Count a multiply-add as two FLOPs. For the efficient implementation,

```text
Jz = g { A z + i [ m_L ⊙ (B z) − B (m_R ⊙ z) ] }.
```

Each of three real matrix applications has two real RHS columns. Two directions cost `2·3·2·2·Gb²=12Db` per sweep. No per-example `J` construction. Reverse replaces A,B with transposes and swaps traces. Define a **planning** FLOP model, not hardware counters:

```text
plane = 2D² + 2DE + 12RDb + (20K + 32 + 18R)D + 5E
stream = L·plane + 2D·(2·512+128)·(1+1/16)
forward = stream + 2DV + 5V + 2D
train ≈ 3·forward
```

The first three plane terms and projection MACs are algebraic. The remaining terms are allowances: 20 per clock lane for gate, scan composition and mixing; 32 per node for RMS, content, anchors and residual; 18 per sweep/node for trace scaling, addition and disk normalization; 5 per route/vocabulary entry for comparisons/softmax equivalents. Transcendental latency, hash/index work, extra copies, padding, optimizer, checkpoint recomputation, optional losses and data pipeline are **not** priced as exact FLOPs. Assumes a potential semantic hit each ID, one write per 16, always pricing copy gate in forward. Stream omits output logits except on the last prompt position. The 3× convention approximates two backward MACs per forward MAC, not exact nonlinear derivatives. Report measured kernels plus the same accounting convention for controls.

| MFLOP/ID unless noted | proxy | small | large |
|---|---:|---:|---:|
| stream, R=2 | 19.33 | 142.70 | 532.14 |
| forward, R=1 / 2 / 4 | 29.82 / 36.19 / 48.92 | 125.71 / 176.33 / 277.59 | 447.45 / 599.33 / 903.09 |
| train R=2 | 108.56 | 529.00 | 1,798.00 |
| train / (6P) | 39.8% | 21.7% | 14.9% |

`6P` is the dense matrix rule of thumb, not a baseline timing. At R=2 the small plane bank is multiplied repeatedly, so even `6·active` would undercount. With full Adam at an illustrative 14 FLOPs/weight/update, add `14P/8192` = .078/.695/3.43 MF per ID, and potentially much worse bandwidth. Rematerializing a full forward adds about one forward's work. If an efficient dense model runs at 5× the effective rate of small Flux it can erase the projected arithmetic advantage. Compression claims require **BPB at fixed money, raw bytes and compute**, reported separately.

### Storage and schedule

Training and prefill arithmetic `O(T[L(D²+DE+RDb+KD)+D(512+128)])` plus `O(TDV)` for scoring all positions in training, or `O(DV)` for last-only prefill; constant-width radix transactions add `O(T)` or comparison sort `O(T log T)`. Streaming token work is the forward expression, independent of prior length. No quadratic term, including the memory address path. For fixed model and bounded R, work per scored token is constant. The tree scan, fixed-depth graph solves and segmented slot transactions are parallel over positions, **not** across dependent planes. A tiled implementation with serial carry propagation is still linear work, not logarithmic end-to-end latency.

Full differentiable training uses `O(P)` persistent weights/gradients/moments and `O(NTL[(K+R)D+E])` saved scalars plus episode records and tiled CE workspace (otherwise `NTV` logits). Truncation substitutes tile length for T but retains the episode tables and carries. Avoid materializing gathered laws `O(NTLD b)` as the tiny oracle does. Example training envelopes: 16 bytes per parameter (BF16 weights and grads, FP32 master and two moments) = .68/6.06/29.93 GiB. A nominal 32 saved BF16 vectors per plane-position at 2,048 positions uses .5/2/6 GiB more, **not a peak guarantee**; FP32 prefix states, routing workspace and framework allocations add to that. Measure before increasing batch. Large full Adam doesn't fit a 24 GB L4; inference can. Fixed-tile inference retains `O(P+N[LKD+M])` state plus bounded scratch, `M` the two stores; do not accumulate prompt outputs. Holding all logits or a transcript is a separate linear caller cost.

| per stream, FP32 traces | proxy | small | large |
|---|---:|---:|---:|
| `4LKD` bytes | 98,304 | 393,216 | 1,179,648 |
| literal `2·2²²·16` | 128 MiB | 128 MiB | 128 MiB |
| semantic `512²·(256+1/8)` | 64.03125 MiB | 64.03125 MiB | 64.03125 MiB |
| total incl. `4D+32` bytes sum/tail/counters | 192.127 MiB | 192.410 MiB | 193.164 MiB |

## 7. Serving model, not a benchmark

**Kernels to build only after gates.** Fuse RMS, gate formation and scan tiles; keep six FP32 carries per channel. For prefill, bucket `(plane,route)` once and reuse the order over sweeps. Combine the two spin components and the two source-modulated components in B's RHS panel. Use batched matrix kernels, epilogue for quadrature, field addition and reciprocal square root. Do not transpose and duplicate the entire bank: use a tiled layout permitting the adjoint access. Scatter inverse permutation into the residual. For batch-one Metal or CUDA, cache a tile in threadgroup/shared memory, keep both shores resident if possible, fuse the return path or pay for a second read. Preallocate buffers and capture fixed-depth launches where supported. Small numbers of groups, adversarial imbalance, two dependent halves, and random table accesses are the main reasons this can lose to a dense kernel.

W4 symmetric weight-only packs of 64 with FP16 scale and two bytes alignment cost `9/16` bytes/weight for U,W,A,B,F. Others FP16; accumulation and temporal state FP32. Keep adjoints tied after packing. Calibrate errors by script, route transitions and horizon; back off to W8 on unstable families and recount. Packed resident = `(9/16)·packedCount + 2·otherCount`. Assume **512 MiB additional runtime/scratch**, one stream, prompt tiles ≤256, streaming in and discarding prompt outputs. No training optimizer, full dequantized shadow, swap, OS, external app or speculative branch included.

| both 256K and 1M | weights MiB | total app MiB | modeled traffic MB/decoded ID |
|---|---:|---:|---:|
| proxy | 26.25 | 730.38 | 9.32 |
| small | 223.20 | 927.61 | 35.74 |
| large | 1,094.14 | 1,799.31 | 129.66 |

Traffic model (decimal bytes): read U and all W once, selected law pages `2R` times (A,B once per direction), F `17/16` times, all controllers once except half the key maps read each ID and the other half every 16. Add `8LKD` bytes trace reads/writes, `64LD` allowance for intermediate activations, 4,096 bytes for table/cache-line traffic. Reuse across RHSs assumed. No bandwidth credit for extra cache hits. Approximate batch-one `tok/s=1000/(trafficMB/BW_GBps + overhead_ms)`, assuming compute fits inside that envelope; prefill seconds `T·stream/effectiveFLOPsPerSec`. The latter effective rate must include dispatch, table initialization and memory stalls; neither peak silicon FLOPs nor a promised rate.

| device scenario | model | prefill 256K / 1M seconds | decode tok/s at either length | stressed decode |
|---|---|---:|---:|---:|
| 8 GB Mac | small | 150 / 599 | 264 | 66 |
| 8 GB Mac | large | 558 / 2,232 | 118 | 29 |
| L4 | small | 12.5 / 49.9 | 716 | 156 |
| L4 | large | 46.5 / 186 | 410 | 98 |

Assumptions, **not measurements**: exact Mac chip unknown; effective 20 GB/s, 2 ms serial overhead per ID, .25 TF/s prefill; stress 5 GB/s, 8 ms, .05 TF/s (5× prefill time). L4 90 GB/s vs [300 GB/s peak](https://www.nvidia.com/en-us/data-center/l4/), 1 ms, 3 TF/s; stress 25 GB/s, 5 ms, .5 TF/s (6× time). A single 1M prompt may take tens of minutes on a laptop even in the favorable scenario. Check cold and hot speed, memory pressure, power/thermal throttling and p95 with other apps open. Prefer small there. If lazy allocation is used, count fully touched pages before calling it a fit.

**Reference envelopes.** For a full causal GQA stack with L and D as above, KV width D/4 and FP16 K,V, cache alone `4LT(D/4)` bytes is **4 / 16 GiB** at small and **12 / 48 GiB** at large for 256K / 1M. Pair work alone `2LD T(T+1)` is 2.25/36.03 PFLOPs and 6.76/108.09 PFLOPs respectively. Reading just the small cache once per ID at 90 GB/s gives at most 21/5.2 tok/s without cache reuse or compression. An illustrative dense SSM with `2D×64` real FP16 carry per plane takes just **4 or 12 MiB** plus convolution/etc., independent of T; it wins on state. At equal total P, W4 dense weight traffic alone is 229 or 1,130 MB/ID assuming one read, a 90 GB/s ceiling of 394 or 80 tok/s. A dense active-size SSM could be faster still. These are analytic comparisons, **not** parameter-matched production checkpoints; use the matched pilot in the decision plan.

**Optional two-token execution.** For greedy generation obtain the target first ID and the auxiliary draft second ID from the same prefix. Verify a two-ID tile from a snapshot, compare draft with the true second argmax and retain only accepted state transitions. On rejection commit the first state, feed the corrected second ID as usual, discard the stale third distribution. Journal only overwritten slots, tails and phase, plus carry snapshots; never clone 192 MiB per branch. For stochastic generation use sequential target draws by default; with a sampled auxiliary proposal q apply `min(1,p(j)/q(j))` and resample from normalized `(p−q)₊` on rejection, using the actual filtered distributions. No speedup credited until verification, rollback, extra head and tail latency are measured. Compare to simple greedy and target sampling; switching the target's exit policy during verification invalidates equivalence.

## 8. Reproduction boundary

`python3 -m unittest discover -s prototype -v` with CPU PyTorch runs seven synthetic checks. `prototype/flux.py` is §2 only, including the real-factorized return exchange and independent streaming update. The tests include non-power-of-two scan lengths, nonzero incoming state, an independent complex energy oracle, real storage capacity rather than just tensor shape, and meta-only sizing. No training step, long benchmark, tokenizer fitting, full episode subsystem, quantized kernel or device measurement is implied. A hard route near a tie can amplify roundoff; exact equality of every long floating-point trajectory is not asserted.
