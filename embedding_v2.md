# Slime Embedding | one vector from the Flux stream

Build a **second checkpoint**, never overwrite the causal LM. The common ancestor is an internally trained, randomly initialized [Slime TRON–Flux](proposal_v2.md) run with a frozen byte-rent dictionary. No outside encoder initializes either model. An open reranker can provide **scores only** after LM training; a strict no-teacher student remains a control. Until a scratch checkpoint clears [the gates](ablations_v2.md) this is a design and budget, not a released embedding model.

## Encoder contract

Use the exact same byte vocabulary, version, frame boundaries and reserved IDs. Encode `[BOS, queryControl, bytes-as-IDs, EOS]` or `[BOS, documentControl, bytes-as-IDs, EOS]`. Don't prepend teacher instructions to the student. Share token table U, all W, β, λ, C, A, B, semantic Q/H/F and the fixed two-sweep schedule across roles. Remove the copy vector and bias, literal dictionary and softmax evaluation; U **remains** as an input table. Never share a carry, column or partial frame between examples, even between a positive pair. No query-conditioned document passes, autoregressive generation, attention pooling or external search during encoding.

Let `y_t=rms(x_final,t) [D]` and `S_end[K,D]` be the **top plane's** carry after EOS. `I` contains only content positions (not padding or control IDs). Exclude empty examples from training; return a validation error for empty online requests. Compute

```text
p = sum_(t in I) y_t / |I|                              [D]
s = sum_k softmax_k(λ_top) ⊙ S_end                     [D]
h = concat(rms(p), y_EOS, rms(s))                      [3D]
v = P h,    embedding = v / max(‖v‖₂, 10⁻⁸)            [256],  P[256,3D]
score(q,d) = embedding(q)ᵀ embedding(d)                scalar
```

P is one bias-free linear projection, newly initialized with normal std `1/√(3D)`. Reject a near-zero vector and track its rate. Mean resists last-token dominance; EOS is a contextual read; the clock read is a summary of the **inputs** to the top plane, not a duplicate of its settled output. Test each contribution. EOS can affect the state, so a content-only final-state variant must take its snapshot **before** feeding EOS. Maintain an FP32 running sum and uint64 count at inference; feed arbitrary compute tiles without changing token frames. No backward pass or storing all positions at serving time.

| inherited checkpoint | new P | total after removing D+1 | one-pass stream MFLOP/ID, approx. |
|---|---:|---:|---:|
| proxy | 393,216 | 45,858,816 | 19.33 |
| small | 786,432 | 407,306,240 | 142.70 |
| large (unfunded) | 1,572,864 | 2,010,382,336 | 532.14 |

Counts use the base LM, without the optional future head. `P_emb=P_LM−D−1+768D`. Stream estimates omit O(D) pooling per ID and `1,536D` final projection FLOPs per item. Live state is the LM total minus 128 MiB plus `4D+8` bytes for pooling, conservatively keeping the same tiny counter allowance. At small this is ~64.414 MiB per stream, **not** per stored document. To batch short examples without allocating a mostly empty semantic table for each, use per-example sparse touched records (at most one new slot per 16 IDs), isolated address spaces and identical overwrite semantics. Report indexing time and transient batch memory.

Store normalized 256-D FP16 vectors: 512 bytes/item, 24.41 MiB for 50,000 documents or 512 MB decimal per million before IDs, metadata and ANN overhead. Accumulate exact dot products in FP32 and rescale if needed. A 1,000-query, 50,000-document exact pilot costs `2·1,000·50,000·256 = 25.6` GFLOPs plus top-k selection. Stream document blocks and retain top-k; no full corpus score matrix required. An embedding index scales with corpus size even though **encoding one document** has fixed carry.

## Training sequence

1. Use only licensed query/document relevance pairs, title–body, section–summary and linked technical descriptions. Split first by source, repository, author/topic cluster and near-duplicate family. Hold back all evaluation corpora and queries from pairing, mining and teacher prompts. Preserve natural negatives and document-length strata. No automatically generated positives from the teacher.
2. Start with frozen Flux, cache `h` on the **training** split and fit only P. Compare EOS-only, mean-only, endpoint-only and concatenation with equal-dimensional output; implement by zeroing omitted blocks for a controlled readout test. Next, if funded, unfreeze top two planes plus role rows, retaining a frozen copy for rollback. This is adaptation of our own scratch model, never a warm start from a third-party encoder. With a frozen trunk, no activation tape is required. When unfreezing, train on complete short items first, then use detached prefixes plus sampled salient tiles; report the gradient horizon.
3. Batch `n` queries with known positive sets `P_i` and candidate sets `C_i` including mined items and verified in-batch negatives. Deduplicate IDs, remove near-duplicate siblings from negatives, mask unresolved judgments and skip empty positive or all-positive rows. With logits `s_ij=score(q_i,d_j)` and temperature `τ=.05`, use

```text
L_rel = mean_i [logsumexp_(j∈C_i)(s_ij/τ)
                 − logsumexp_(j∈P_i)(s_ij/τ)].
```

One valid direction suffices; do not reverse when multiple queries for a document have incomplete labels. Trial batch 32, AdamW for P at `10⁻³`, top planes at `10⁻⁵`, 5% warmup, norm clip 1. Compare at equal paid time and evaluated pairs. The dual-encoder and contrastive starting points are informed by [DPR](https://arxiv.org/abs/2004.04906) and [E5](https://arxiv.org/abs/2212.03533); these are proposed hyperparameters.

## On-policy error mining and open scoring

“On-policy” means the current student's **retrieval distribution** determines what gets scored. It is not reinforcement learning and it is not a one-time teacher-mined dataset. [ANCE](https://arxiv.org/abs/2007.00808) motivates refreshing hard negatives. The following loop and thresholds are experiments.

1. Snapshot student `s_r` including tokenizer, pooling and index revision. Re-embed the train corpus (or reproject cached h if only P changed). For 1,000 training queries retrieve exact top 50, excluding self and known duplicates. Log high-ranked nonpositives above the first known positive, missing positives and low margins. Unjudged does not mean negative.
2. Form up to eight distinct pairs/query: a known positive even if missed, up to four student outrankers or nearest alternatives, two diverse lower-ranked confusions and one random control. Keep the candidate source and student rank. Include easy queries, not just failures. Do not use test relevance to choose candidates.
3. On future authorized AWS compute only, score locally with frozen [Qwen3-Reranker-0.6B model card](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) (Apache-2.0 as listed; [paper](https://arxiv.org/abs/2506.05176)). Pin revision and license before use. Use the teacher's **own** tokenizer and documented yes/no template, with a fixed retrieval instruction. Use `t_ij=logit(yes)−logit(no)` at the answer position. Freeze scores and never copy weights, token IDs or internal representations. No hosted API or private research inputs. Limit each scored pair to 512 teacher tokens including wrappers; for long documents select a deterministic lexical evidence window and mark truncation. Suppress negative supervision when the relevant passage may be outside that window.
4. On a separate judged calibration split fix a temperature `T_teacher` by binary log loss. If teacher ranking on labeled slates doesn't beat the current encoder, skip distillation. Never override human positives. Mask uncertain unjudged pairs (calibrated probability .35–.65); flag strong contradictions for review. Use high-confidence unjudged examples as soft targets, not hard negatives. Require at least two retained items and one trusted positive per distillation slate `A_i`. On that *same* slate use

```text
teacher_i = softmax(t_i / T_teacher)
student_i = softmax(s_i / .05)
L = L_rel + .3 mean_i KL(stopgrad(teacher_i) || student_i)
```

5. Fit `s_(r+1)`, **refresh its index and retrieve again**. Run two rounds at most in the pilot. Cache scores only for identical pair, text window, instruction and teacher revision. Compare supervised only, fixed first-round negatives, refreshed student negatives without teacher, and refreshed negatives with teacher at matched cost. Track novel outrankers, judged false-negative rate, agreement with human labels and gain by language. If round two is skipped, do not claim a measured refresh benefit.

## Evaluation and rejection

Use exact retrieval first, lexical BM25, scratch EOS/mean and supervised dual encoder controls. Report nDCG@10 primary, Recall@10/100, MRR@10, per-language scores, STS Spearman, encode bytes/s, p95 query latency, document throughput, peak memory, index size and update time. Use licensed held-out subsets from [BEIR](https://arxiv.org/abs/2104.08663) (e.g. SciFact, FiQA, NFCorpus) and [MTEB](https://arxiv.org/abs/2210.07316) retrieval, semantic similarity and clustering, plus separate Hindi/English, code and long-document sets. Record exact tasks, splits and revisions; a subset is not a leaderboard average. Report 95% paired query-bootstrap intervals, clustered by source. Select on development only, test once. Monitor overlap with LM pretraining separately.

* Keep three-way pooling only if ≥.01 absolute nDCG@10 above the best single readout without >5% latency regression. Keep unfreezing only for another ≥.01 and no >.02 worst-language loss. Disable semantic transactions as a control; retain them for embeddings only if long retrieval improves ≥.02 without short loss >.005. No near-zero embeddings accepted.
* Keep refreshed ranking with teacher only if ≥.02 nDCG@10 over supervised and ≥.01 over both static mining and refreshed no-teacher, with a positive paired lower bound vs supervised. Stop on >5% judged false negatives in a stratified 100-pair audit, >.02 worst-domain loss, >.01 STS degradation or any split leakage. Require ≥.005 incremental second-round gain to justify more refreshes.
* Place unique evidence near the beginning, middle and end of 8K, 64K, 256K and 1M documents. Compare a single vector against separately indexed 2K passages with max document score and identical retrieval pool. Require ≥90% of passage Recall@10 and ≤10 pp positional spread before claiming long single-vector retrieval. If it fails, offer passage indexing **with the increased storage disclosed**: 1M IDs need 512 nonoverlapping 2K vectors, 256 KiB before metadata. Keep query and document clocks separate. If ANN is later introduced require ≥.98 top-10 agreement by recall versus exact ranking.

## Pilot cap, included once as stage E

Price at the [L4 ceiling](ablations_v2.md) ₹66.50/h. CPU reference and costing only in this checkout. Future items are envelopes, not measured rates.

| future work | L4 hours | ₹ |
|---|---:|---:|
| Encode 50K train documents, readout controls and supervised fit | 3 | 199.50 |
| Two student snapshots, mining, fixed vs refreshed controls | 2 | 133 |
| Teacher calibration and scoring | 2 | 133 |
| Distillation and optional top-plane comparison | 2 | 133 |
| Held-out pilot evaluation | 1 | 66.50 |
| **Total** | **10** | **665** |

At 256 student IDs/document, first encoding alone is 12.8M IDs (~1,186 IDs/s if all three hours went to encoding). Two rounds × 1,000 × 8 = 16,000 teacher pairs before calibration; at the cap 8.192M teacher tokens. Reserve 15 minutes for calibration and load, leaving 6,300 seconds: need ≥2.54 pairs/s (~1,301 tokens/s at full length). Measure a small batch first. Reduce query count symmetrically or skip the teacher, never omit the refresh silently. Long-context certification, top-plane training if it won't fit, full public suites and rebuilding a large production index require separate budget gates. If the LM gate fails or the cap runs out, stop and retain the simpler supervised result.
