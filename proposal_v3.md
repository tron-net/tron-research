# Slate v3 | executable specification

Private, Pinout Labs. Slate is a non-transformer model built from Tron nodes arranged in Flux layers. Start with **45,499,458 parameters**, 180.346 MiB of stream tensors and the [L4 screen](README_SMOKE.md). No measured GPU rate, effective context length or evidence of sentience is claimed. [Research and rejection rules](research_v3.md) distinguish experiments from implemented behavior.

## Delta from specification 2

| Retained | Changed in v3 |
|---|---|
| Six learned clocks, hard graph switch, trace-difference bonds, alternating shores, two reciprocal sweeps, tied lexical table. | The v2 PyTorch plane and affine scan supply the weights and temporal operator. Sorted padded panels apply shared laws to multiple tokens. New energy and route diagnostics. No attention or MLP inside Slate. |
| Literal 4-ID successor and learned mixture. | Three offset maps instead of two padded tag maps, verified by a common 2²¹-ID tape; 15 continuation anchors. 100 MiB plus anchors instead of 128. Explicit expiration, not unbounded retrieval. |
| Mid-stack semantic column, learned two-part address, tied encoder/decoder. | Key on endpoint, compress mean activity **plus fast trace**, check 32-channel cue similarity. FP16 records and byte validity instead of bit validity. Paired in-tile weak supervision, reconstruction and short raw replay. |
| Scratch byte rent, canonical BPB, truncated gradients. | Finite sample, one rent, smaller shortlist, streaming documents, checkpointed optimizer boundary. No future-token head. Two detached diagnostics add 33,345 proxy parameters. |
| 256K and 1M via repeated identical tiles. | Partial reset for explicitly linked documents. Default training is a systems screen, **not** the long-stream curriculum. Default GPU probes through 256K; 1M selectable. |

## 1. Interfaces and graph

`slate.model.Slate(config)(ids, state=None, targets=None, lastOnly=False)` consumes one nonempty `int64[T]` stream. It returns log probabilities `[T,V]`, updated mutable state, scalar auxiliary loss and diagnostics. `lastOnly=True` projects only the last row for inference; do not supply targets then. Batch multiple streams by separate calls with separate states, not a shared table. The trainer accumulates multiple single-stream microbatches. A returned state is detached for truncated backpropagation; clone it first to fork. `None` starts from zero or invalid entries. IDs must be in the configured vocabulary.

Use `D` channels, `L` planes, `b` nodes per shore, `G=D/(2b)` groups, `E` alternatives, `K=6`, `R=2`. Let `A` be the semantic code alphabet, `H` payload width, `s` consolidation stride, `M` literal slots per bank, `N` tape length. Default `V=16384, A=512, H=128, s=16, M=2²², N=2²¹`. The CPU fixture uses `V=320, A=4, H=8, s=4, M=N=128`. Tensors below omit time unless needed.

| configuration | D | L | b | G | E |
|---|---:|---:|---:|---:|---:|
| tiny | 32 | 2 | 8 | 2 | 4 |
| proxy | 512 | 8 | 128 | 2 | 64 |
| small | 1,024 | 16 | 256 | 2 | 88 |
| large | 2,048 | 24 | 256 | 4 | 148 |

Observe ID `i_t`, transact the literal column, embed `x=U[i_t]`, `U[V,D]`. At each plane use `rms(x)=x/sqrt(mean(x²)+1e−6)`. Each has independent `W[D,D], β,λ[6,D], C[E,D], B₀,B₁[E,G,b,b]`. Suppressing the plane index:

```text
u = rms(x)                                     v = tanh(Wu)
w[k,:] = 2^(−a[k]) sigmoid(u+β[k,:])           a = (0,3,7,11,15,19)
m = Σ_k softmax_k(λ) ⊙ S_previous[k,:]        S [6,D] FP32
S_new = (1−w) ⊙ S_previous + w ⊙ v
f = u+m                                       l = Cf
e = first argmax l                             g = sigmoid(l[e])
```

Each write is a convex correction. For two transitions `(a,c)=(1−w,wv)` the later composed with the earlier is `(a₂a₁,c₂+a₂c₁)`. `prototype.flux.affineScan` recursively composes pairs and fills intervening prefixes; shift the result for strictly prior reads. Work `O(TKD)`, parallel span `O(log T)` within a tile. Coefficients do not depend on future tokens or the incoming carry of this plane. FP32 protects the slow clocks from BF16 rounding to unity; very small gates can still vanish and hard decisions can amplify roundoff. Do not promise bit-identical CUDA trajectories.

Roll `f,m` by `0, floor(b/2)` on alternating planes starting at zero, then reshape to `[G,2,b]`. In each group use two real components per node, expressed here as complex numbers:

```text
h = 1 + i f
J_ij = g (B₀[e,gp,i,j] + i B₁[e,gp,i,j](m_left[i]−m_right[j]))
P(q) = q / sqrt(.25² + |q|²)
z_right = P(h_right)
repeat twice:
    z_left  = P(h_left  + J z_right)
    z_right = P(h_right + Jᴴ z_left)
x ← x + inverseRoll(flatten(Im z))/sqrt(L)
```

Group index `gp` is distinct from gain `g`. No `D→expanded→D` token MLP. Two sweeps use the same law and do not advance that plane's clocks. For a frozen token and plane the energy is

`−Re(h_leftᴴ z_left + h_rightᴴ z_right + z_leftᴴ J z_right) − .25 Σ_j sqrt(1−|z_j|²)`.

With one shore fixed, align `(Re z, Im z, sqrt(1−|z|²))` with `(Re q, Im q, .25)` to maximize their dot product. This gives P and cannot increase exact energy. It is not a proof of LM descent or global convergence. The logger reuses the final right field so the interaction is counted once, normalizes per node and averages layers. `prototype/testFlux.py` supplies the independent complex oracle.

Sort by route. For `T≥2E` pack eight token lanes per panel; otherwise use one. Offset each sorted position by `route*(panelWidth−1)` so different routes never share a panel. Fill holes with dummy inputs, discard all dummy outputs, restore temporal order. Compute `B₀z + i(m_left ⊙ B₁z − B₁(m_right ⊙ z))` with combined RHS columns; transpose and swap traces on return. The eager implementation gathers one law per **panel**, including padding, not one separate matrix J per token. Gradients sum back to selected page rows. The hard index has no task derivative; the winning gain and a soft balance loss train the router.

## 2. Episodic transactions

Both columns use `slate/memory.py`. For a tile, sort writes by `(slot,time)` after disjoint bank offsets. Binary-search the predecessor strictly below the read cutoff. If the predecessor belongs to another slot, read the incoming table. Commit only the last write to each touched slot. No full-table scan on a tile. Differentiable in-tile reads select their producer's value; committed tensors are detached. The literal cutoff is `t+1`, semantic `t` in local zero-based time. Addresses come from the observed IDs or **pre-injection** states only. Sorting future writes cannot make them predecessors.

### Literal: direct lookup and span repair

* Tape `int16[N]` holds observed IDs modulo N, safe for both vocabularies. `int64[3M]` holds absolute successor positions, initialized −1. Shared tabulation constants `int32[3,4,V]`, generator seed 371, give one slot per bank by XOR of the four position-specific entries. Maps are fixed; trust is learned. No learned similarities for byte-exact cues.
* At zero-based time t≥4 write t with strength one under IDs `[t−4,t)`, replacing each previous pointer there, then query the four ending at t. A candidate j must be ≥4, `t−j≤N−5`, and `[j−4,j)` must exactly match the query. Use the newest verified j or −1. Fetch from the pre-tile tape or current tile according to absolute position; commit tape writes afterward. This covers overlapping repeats without predicting from an unobserved successor.
* Keep the last 15 direct results `int64[15]`. On a miss, for age `a=1…15` try the direct anchor j from `t−a` in increasing age order. Require `j≥4`, `t−j<N` and exact equality of `[j,j+a)` and `[t−a+1,t+1)`. Predict the ID at `j+a≤t`. No recursive renewal of fallback anchors. Older spans can be continued by new direct matches. Lookup does not certify a correct continuation or identify which occurrence the user meant.
* After the top plane, `y=rms(x)`, `p₀=softmax(Uy)`, `c=sigmoid(w_copyᵀy+b_copy)` on a candidate k, else zero. Use `p=(1−c)p₀+c·onehot(k)` via log-sigmoid and log-add-exp. There is **no forced copying**. Exact bytes require matching ID segmentation or an equivalent decoded path. For an externally supplied valid absolute range inside the tape, concatenate the two modular slices if it wraps and decode the IDs; this is a diagnostic read, not the learned answer. Outside the ring expire and report unavailable.

The 1M horizon fits twice in the tape, not indefinitely. Absolute counters are Python integers; pointers and tile keys use signed int64. Start a new stream before integer overflow. Clearing state on a new independent document invalidates every address.

### Semantic: consolidate, screen, broadcast

After plane `L/2` (one-based), let `p_t=rms(x_t)` **before** any read and let `m_t` be that plane's prior mixed trace in original channel order. Maintain `partial[D]` FP32 and integer phase modulo s. For every completed nonoverlapping group:

```text
d = rms(Σ_group (p_t + m_t)/s)
q_t = reshape(Q p_t, 2,A)            Q [2A,D]
k_t = reshape(Kw p_t, 2,A)           Kw [2A,D], endpoints only
slot(logits) = A argmax(logits[0]) + argmax(logits[1])
record = fp16([tanh(F d); p_endpoint[:32]])       F [H,D]
```

Every endpoint overwrites one slot at `slot(k)` after the read; no partial record, averaging across unrelated records, or future-surprise gate. Clear its completed sum; carry any remainder. Every position reads `slot(q)` using the same structure. Values `[A²,H+32]` FP16, validity `[A²]` bool. If the returned payload is v with tag u, then

```text
trust = valid · clamp((cos(p_t[:32],u)−.35)/.4, 0,1)
gain = trust · ∏_j sigmoid(max(q_t[j]))
x_t ← x_t + gain Fᵀv / sqrt(L)
```

One decoded event is shared by the upper planes. This is the only workspace-like operation. A slot dies on the next write to that address, or on full reset. A quiet slot never fades. The guard can veto a read, not undo a bad write. Record compression relative to storing all `s×D` FP32 contributions at proxy is `32768/320=102.4×` before metadata; it is lossy, order dependent through traces and not a semantic guarantee. Raw literal IDs are retained separately. With uniform unrelated writes, ideal conditional survival at 256K/1M is 99.978%/98.918% for at least one literal pointer before expiry and 93.94%/77.88% for a semantic slot. See [research](research_v3.md) for failure decomposition; these are **not** measured recalls.

## 3. Stream and session protocol

| Event | State transition |
|---|---|
| Compute tile, same document | Reuse all state, including partial sum, phase, absolute time, anchors and ring. Discard outputs after use. Detach between training tiles. |
| Independent training example, user change, deletion or new session | Pass `None`/`newState()`. Clear every plane, both stores and pending byte frame. Never share the service's mutable state across users. The loader never uses partial reset. |
| Explicitly related documents, same authorized session | Optional `model.newDocument(state)` retains only semantic records and validity. Flush the byte frame first. Clear fast state, tape, maps, anchor history, position and group phase/sum. Start the next document at BOS. Exact cross-document reproduction is deliberately lost. For a continuous authorized dossier requiring verbatim access use one stream with explicit in-band separators and **no** partial reset. |
| Paused continuation | No default persistence for inference. An authorized caller may serialize the returned tensor/counter dictionary at a completed frame with frozen model and tokenizer identifiers, owner and expiry. Restore only with an exact match and before expiry; otherwise reset. Keep pending bytes externally if not flushed (≤255). Loading a partial-reset session must not restore literal data. No multiuser service, authorization or retention manager is included. |
| Training interruption | A distinct trusted checkpoint includes the entire current carry, replay tile and deterministic cursor plus weights, optimizer, scheduler and RNG. The tape contains recoverable text. Protect checkpoints like raw inputs. See the [runbook](README_SMOKE.md). |

Reasoning across positions can use upper traces to accumulate successive retrieved events. A second address based on a previous read requires feedback through emitted IDs (e.g. generate an intermediate key, then query it). No unrestricted recurrent address search, transcript reread, or positional interpolation. A multi-hop test must vary edge order and score intermediate errors. This is a capability hypothesis, not implemented chain supervision.

## 4. Tokenization and training loss

`ByteRent.fit` takes training bytes only. Frame from document byte zero in chunks of 256 bytes. No Unicode normalization; raw byte IDs 0…255, out-of-band controls 256…271 (BOS=256), remaining IDs assigned by byte-string order. Count all within-frame 2…24-byte strings in the capped sample; keep up to `2(V−272)` by decreasing `count·(length−1)`, lexicographic ties. Reject insufficient distinct pieces. Initialize on raw counts, then smooth each active count by .5 and normalize.

Trie Viterbi minimizes `cost[j]=min_{p ending at j} cost[j−|p|]−log₂ P(p)+ρ`, tie to longer final piece. Use fixed `ρ=1` bit in the smoke. Recount emissions, drop the bottom `ceil(.2·removable)` pieces clipped at target, ranking by `usage·(best cost without the piece on its own bytes − its price)` under the current costs, lexical ties. Refit survivors on the latest counts, then do two final refits at target. Never remove singletons. Serialize counts as hex-keyed JSON and rent. A frame can use its own future bytes for segmentation; causality is **over IDs**. Freeze committed prompt boundaries; tokenize the answer separately, never retokenize generated history. Renting by held-out equal-cost BPB, larger shortlists, multilingual strata and embedding adaptation remain outside this screen.

The trainer starts random: `U,Q,F` normal SD `D^−.5`, `Kw=Q` copied once, `W,C` uniform ±`D^−.5`, laws normal SD `b^−.5`, clock bias and mixture logits zero, copy weight zero and bias −3. Monitor uses PyTorch linear defaults. Set `Bal(z)=classes·Σ stopgrad(hard frequency)·mean softmax(z)`, averaging over halves for product codes. Tile loss in nats:

```text
L = mean −ln p(target)
    + .01 mean_planes Bal(l)
    + .1 [ Align + .01 (Bal(q)+Bal(k)) + .1 Reconstruction ]
    + .01 BCE(confidence, stopgrad(argmax p == target))
    + .01 CE(nextRoute, stopgrad(e_top,t+1))
```

For each endpoint take the next occurrence of the same ID in the tile or itself if absent. `Align` averages cross-entropies from that query to the stopped endpoint key winners and vice versa, over both halves. This uses future occurrences as **labels only**. There is no derivative through integer writes. `Reconstruction=mean((Fᵀv−stopgrad(d))²)` decodes each freshly rounded record, not a hallucinated historical target. No endpoints means no key, alignment or reconstruction term. Payload reads can train the historical encoder within the same unroll. The monitor `Linear(D,E+1)` sees detached y, with one binary logit and E next-route logits. The final position has no next-route label; a one-token tile omits that term. Monitor outputs are not fed to the LM or computed during probing. No autonomous goal, learned stopping, test-time optimizer or free-running self-model.

Use AdamW, peak `3e−4`, β=(.9,.95), decay .1 except rank-one parameters, biases and clock logits, global clip 1. Linear warmup for `max(1,round(.03 steps))` then cosine to 10%. FP32 parameters, carries, reductions and moments; CUDA BF16 autocast with no scaler. Each microbatch is one tile, scaled by its fraction of scored IDs in the accumulation group. BOS is input only; last target is the last content ID, no EOS or across-document loss. `BPB=Σ NLL/(ln(2)·Σ decoded target bytes)`, canonical path, excludes auxiliaries. Repeated examples count toward cost.

Every eighth update with accumulation >1 replaces the final microbatch with the previous update's first fresh input/target tile. Replay with fresh empty state, discard its carry, leave the live stream and cursor untouched. Bounded one-tile training buffer, not prioritized replay or a serving store. The first replay ID can be a continuation rather than BOS. The new weights see stale detached state after each optimizer step; log drift against fixed-weight prefix re-encoding before a quality run.

### Scale curriculum, specified but not run by the smoke CLI

Keep the same state layout and 512-ID training tiles initially. Sample by scored IDs, not number of documents. No arbitrary concatenation of unrelated examples.

1. 55% at 2K–8K: coherent documents, route balance, repeated cue pairs, short in-tile bindings to train the writer.
2. 25% at 8K–64K: linked dossiers and synthetic labeled key edits, aliases, missing keys, intermediate hops; randomize frame phase and source position. Use a held-out generator family.
3. 15% at 64K–262,144: continuous streams, decile-balanced queries and no-answer cases. Replay paired historical source and query tiles with gradients in separate audit batches; do not treat gradients through detached prefixes as available.
4. 5% at 262,144–1,048,576+: at least one full 1M stream, preserve short rehearsal, audit fixed weights across full streams, measure late-position drift, interference, reset isolation and actual scan/step agreement. Reject length claims without the [gates](research_v3.md). The default screen does not synthesize a curriculum from short web pages.

## 5. Reproducible ledgers

Run `python -m slate.ledger` and `python -m unittest discover -s tests -v`. Weights count tied storage once. Meta allocations check all sizes; this does not train the larger models.

| scalar parameters | proxy | small | large |
|---|---:|---:|---:|
| lexical VD | 8,388,608 | 16,777,216 | 33,554,432 |
| writes LD² | 2,097,152 | 16,777,216 | 100,663,296 |
| clocks 12LD | 49,152 | 196,608 | 589,824 |
| router LED | 262,144 | 1,441,792 | 7,274,496 |
| laws LEDb | 33,554,432 | 369,098,752 | 1,862,270,976 |
| Q and Kw 4AD | 1,048,576 | 2,097,152 | 4,194,304 |
| tied payload HD | 65,536 | 131,072 | 262,144 |
| copy D+1 | 513 | 1,025 | 2,049 |
| monitor (D+1)(E+1) | 33,345 | 91,225 | 305,301 |
| **total** | **45,499,458** | **406,612,058** | **2,009,116,822** |

Tiny: 16,326 parameters and 6,408 state bytes. The controls match total proxy parameters, not active work: 45,756,928 for pre-RMS RoPE windowed MHA, 45,468,704 for a real diagonal selective SSM. Tiny controls 16,352 and 16,104. Slate's bank sparsity does not spare the dense optimizer traversal.

| live tensors per stream, bytes | proxy | small | large |
|---|---:|---:|---:|
| maps, tape, anchors `24M+2N+120` | 104,857,720 | 104,857,720 | 104,857,720 |
| records, validity, partial `A²(2H+65)+4D` | 84,150,272 | 84,152,320 | 84,156,416 |
| traces `24LD` | 98,304 | 393,216 | 1,179,648 |
| **sum bytes** | **189,106,296** | **189,403,256** | **190,193,784** |
| **MiB**, either length | **180.346** | **180.629** | **181.383** |
| v2 design MiB | 192.127 | 192.410 | 193.164 |

Also two scalar counters (16 bytes as int64 on wire), object/allocator overhead, `48V=786432` bytes shared tabulation constants and `24L` shared clock-rate bytes. FP32 weights 173.57/1,551.10/7,664.17 MiB. Proxy minimum serving tensors ≈354.67 MiB with one stream and hash constants, before working memory. Versus v2, save ≈11.78 MiB per stream, add ≈.127 MiB proxy monitor weights and .25 MiB shared hash constants. Extra traffic: one more 8-byte pointer per read/write and 64 more semantic bytes per read and per group write. The eager fallback compares up to `16×15` ID pairs per position, even on a direct hit; cache misses, materialized index tensors and sorting can outweigh saved bytes. No W4 or custom kernel speed claim.

### Planning arithmetic

Two FLOPs per MAC. `B₀` and two uses of `B₁` on two components in each direction give `12Db` per sweep. V2 allowances retained for elementary functions, plus D for trace aggregation and `6·32+10` for tag checking.

```text
plane = 2D² + 2DE + 24Db + 188D + 5E
core = L plane + 2D(2A+H)(1+1/s) + D + 202
forward = core + 2DV + 5V + 2D
train ≈ 3 [forward + 2DH/s + 2D(E+1)]
```

| MFLOP per ID, ideal unpadded | proxy | small | large |
|---|---:|---:|---:|
| stream core | 19.328 | 142.697 | 532.140 |
| full scoring | 36.188 | 176.335 | 599.334 |
| training estimate | 108.789 | 529.601 | 1,799.933 |

The last two additional train terms are reconstruction and monitor MACs (8,192 and 66,560 FLOPs forward at proxy). Three times forward is a convention, including an overestimate for detached monitor inputs. V2 proxy estimate 108.56 MF/ID. `lastOnly` pays a vocabulary projection per **tile**; eager prefill still runs reconstruction and diagnostics. For actual graph arithmetic multiply the bond term by `panelWidth·ceil((T+(E−1)(panelWidth−1))/panelWidth)/T`: 960/512 at the proxy default. This adds about 11.01 MF forward per full tile ID, before backward. Indexing, energy logging, optimizer, partial groups, replay, checkpoint copies and memory stalls are not hidden in a peak-TFLOP prediction.

At stream length n and bounded tile T, comparison sorts and searches add `O(n log T)` to `O(n·[L(D²+DE+RDb+KD)+D(A+H+V)])` for scoring; fixed T gives linear work. Token-at-a-time work has no history-length term. Peak inference memory is weights plus stream tables plus bounded tile scratch. Training also saves `O(TV)` logits and activations, FP32 scan history, panel gathers and gradients, plus a rollback copy of the carry and possibly fresh reset states. FP32 parameters, gradients and Adam moments alone at 16 bytes/parameter take .678/6.059/29.938 GiB; large full Adam is outside an L4. The tape is included in state; the caller must not accumulate outputs to claim constant storage.
