# Slime | Ranked experiments and AWS credit ledger

**Decision for Misbah:** authorize at most stage A as a future first month, not the full program. All rows are estimates for future work. No reservation, benchmark, award or instance is implied. Use [proposal](proposal.md) for shapes and [report](report.md) for source evidence.

## 1. What a GPU-hour means here

USD 7,900 × ₹95 = ₹750,500. From 1 Jan 2027 through **31 July 2028** there are 19 full months, so only **$1,330** (₹126,350) is sustainable at $70/month; ring-fence the remaining ~$6,570 for baseline charges. Treat non-GPU project costs as spending from the same $70. No unused partial December assumed. Verify actual balance, service eligibility, tax, expiry and [credit terms](https://aws.amazon.com/awscredits/) before any commitment.

US East (N. Virginia), Linux single-GPU Spot scenarios, not a live account quote:

| Code | Instance | Reference and budget rate |
|---|---|---|
| L | [g6.2xlarge](https://aws.amazon.com/ec2/instance-types/g6/), L4 24 GB | [Public price snapshot](https://comparecloudservices.com/providers/aws/services/amazon-ec2/pricing/g6-2xlarge) $0.5822/h Spot on 29 Dec 2026; plan **$0.60/h = ₹57** |
| G | [g7e.2xlarge](https://aws.amazon.com/ec2/instance-types/g7e/), RTX PRO 6000 Blackwell Server 96 GB | [Public price snapshot](https://comparecloudservices.com/providers/aws/services/amazon-ec2/pricing/g7e-2xlarge) $2.49/h Spot same date; plan **$2.50/h = ₹237.50** |

These third-party snapshots move. Before spending, check [AWS history](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances-history.html) by AZ and [Spot pricing](https://aws.amazon.com/ec2/spot/pricing/), GPU quota, region rights and capacity. Wait or reduce scope if above rate; no unattended On-Demand fallback. Prefer L for all sub-1B work. A G job must sustain >4.17× L throughput for lower token cost when both fit.

`hours = consumed non-pad positions / sustained positions per second / 3600 × 1.20`. Use decimal B/M, binary K lengths. Sustained rate includes training forward/backward, rematerialization, optimizer and input, not checks/restarts. 20% load on productive hours is a reserve (8% periodic saves, 7% replay/restarts, 5% validation/startup); explicit evaluation and calibration rows are additional hard caps. No training iteration or effective FLOP rate has been measured. Single GPU throughout, hours equal billed instance-hours in this model.

| Case | Assumption before reserve | Loaded h/B | Sanity check on useful training FLOP/s |
|---|---:|---:|---|
| L, 100M at 2K | 80M positions/h (~22,222/s) | 15 | R 0.715G/position → ~15.9 TF/s |
| L, 100M long continuation | 48M/h | 25 | R 0.793G at 8K → ~10.6 TF/s |
| L, 352M mixed lengths | 24M/h | 50 | R 2.428G at 2K → ~16.2 TF/s |
| G, 2B mixed lengths | 24M/h | 50 | R 13.27G weighted → ~88.5 TF/s |

For equal caps we conservatively use the same speed target within a group, not the same arithmetic. At the first 200 stable updates measure non-pad positions, labels, bytes, FLOPs and actual $/M. Reforecast with measured rates. At half speed training costs double; do not silently shorten just one arm. Alternative kernel rows below are explicit hour ceilings with correspondingly lower minimum throughput.

## 2. Experimental contract

- **P**: 12 layers × 768, FFN 2,048, 12Q/3KV ×64, bridges 6/12. D and W 99,502,848; R 99,504,384. **M**: 18 × 1,280, FFN 3,456, 20Q/4KV ×64, bridges 6/12/18. D and W 351,648,000; R 351,651,840. Same 32,768 tokenizer and 1,024/16,384 caps as target. D all full, W single wide bridge, R tied local then wide. Same bridge-site RoPE bases in each control. No proxy weights move up a size.
- Hold tokenizer, split, ordered data stream, initialization of corresponding tensors, labels, LR schedule, effective batch, optimizer and implementation fixed unless named. For filtering, hold domain proportions and family split, not document order. Log checkpoints every 5% and at compute-matched boundaries. Compare common-token endpoints **and** BPB vs cumulative useful FLOPs and billed time across the overlap, during the common flat LR segment. At 2K P costs D/W/R ≈0.7102/0.6866/0.7149G train; W gets ~4.1% more tokens than R for equal FLOPs. Interpolate only between adjacent logged points, never extrapolate a win. Match LR phase in a confirmatory run.
- Primary metric: macro BPB on fixed 2 MiB raw per stratum (prose, code, math, multilingual; no control-token loss). Report micro BPB too. Gains below are **relative reductions**, percentage points (pp) for accuracy. Use forced-choice CE as well as exact completion; tiny-model generation at floor is not a tie. Include new template families and real code retrieval. No model selection on final benchmarks.
- Pay routine BPB and 2K forced-choice tests from the 5% validation reserve, not the generation rows. For each A/B training arm score 1,000 two-example binding groups at 2K split evenly near/remote, balanced between changing the alias and changing the definition; include random names, conflicting keys and overwrite tests. That is ≤4.10M positions per arm. Use a 64 KiB/stratum dev subset every 5%, full BPB at the endpoint. Time this in A0; reduce interim frequency before dropping the endpoint. For the extra B3/C3 comparison, 512 groups at 8K per finalist ×2 finalists ×2 examples ≈16.8M positions, leaving ~23M of 40M for other lengths and precision tests. Report confidence intervals, not just threshold crossings. A few pp at this size may be indistinguishable from noise.
- Bootstrap by source family or pair group (10,000 draws, paired 95% interval); report per-seed signs, mean and spread separately. One seed screens, not confirms. Freeze one primary contrast before B, repeat on two fresh paired seeds and a held-out split; require both signs positive and pooled family interval excluding zero for the chosen gain. Three seeds still give poor seed uncertainty. Resolve inconclusive results in favor of simpler W or D. Exploratory X findings require new confirmation before adoption.

### A — first spend, rank order

Rows show **GPU only**; infra allowances and cumulative totals follow. All four training runs start independently, seed 17. The filtered recipe is fixed in advance; if A2 fails, finish architecture comparisons on the same stream or stop, don't change only one arm.

| Rank | Hypothesis and change vs control | Size, positions | GPU h | ₹ | Continue only if |
|---|---|---|---:|---:|---|
| A0 | Fit, packing, tokenizer screen, cached-vs-full, save/reload, throughput | P, ≤20M disposable incl. smoke steps | L 2 | 114 | round trips exact, no cross-doc influence, FP32 tiny logits within 1e−4, restart reproduces next batch, sustainable rate and <85% VRAM |
| A1 | D uniform after mandatory cleaning: anchor | P 1.5B, 2K | L 22.5 | 1,282.50 | finite, declining dev BPB, no contamination or unexplained divergence |
| A2 | D scored mixture vs A1: quality per byte | P 1.5B, 2K | L 22.5 | 1,282.50 | ≥1% macro BPB gain at equal spend, no stratum >1% worse; otherwise retain uniform |
| A3 | W vs A2: cap most KV cheaply | P 1.5B, 2K | L 22.5 | 1,282.50 | ≤0.5% BPB regression, ≤2 pp recall drop, actual cache reduction ≥30% at 2K |
| A4 | R vs A3: refreshed query resolves binding | P 1.5B, 2K | L 22.5 | 1,282.50 | ≥0.5% BPB gain or ≥3 pp paired accuracy at equal compute, other metric within 0.3% BPB / 1 pp, ≤10% decode slowdown |
| A5 | Replay eval and profile R/W/D | four P runs; ≤20M scored + ≤100k generated positions | L 6 | 342 | compare actual memory and $ curves; if both architectures fail, keep D and revisit data |

**A = 98 L hours, ₹5,586 GPU + ₹760 allowance = ₹6,346 ($66.80)**. This screens only up to 2K. The remote portion at 2K is deliberately narrow: split distances at 1,024 and drop examples when tokenization moves them across the intended boundary. If A0 predicts overrun, a conservative stop after A0–A2 and A5 costs at most 53 L h + $8 = **$39.80, ₹3,781, 0.50%, 0.57 months**. At half rate rerun the forecast before either training pair.

### B — replicate before interpreting

Choose R/W if R survives, otherwise W/D if W survives. Use the selected data policy for both. If a policy changed after A, A is not a third replicate.

| Rank | Test | Size, positions | GPU h | ₹ | Gate |
|---|---|---|---:|---:|---|
| B1 | Two new paired seeds 29, 43; repeat the primary contrast | 4 × P 1.5B at 2K | L 90 | 5,130 | reproduce the corresponding A gate and uncertainty rule |
| B2 | Can the effect survive longer distractors? Branch both seed-29 pre-decay checkpoints at 1.2B, not their final weights | 2 × P +0.4B (25% 4K, 75% 8K) | L 20 | 1,140 | ≥3 pp binding gain for R vs W or W within 2 pp of D, short BPB loss ≤0.5%, BF16 cache as predicted ±10% payload |
| B3 | Compare 2K/4K/8K, local wrap and quantization | P ≤40M scored, ≤150k generated | L 10 | 570 | Q4 ≤1% BPB and ≤2 pp recall degradation vs BF16; otherwise Q8; fail on empty-final increase >1 pp where measurable |

**B = 120 L h, ₹6,840 GPU + ₹1,140 allowance = ₹7,980.** Use the extension LR flat for half of B2 then cosine to 10%. Do not rank architectures if both are near chance: first establish >60% individual two-choice accuracy at 2K. If no new signal, stop or take the simpler validated model to embedding.

### X — optional mechanism tests, not a mandatory sweep

Prioritize X1–X3 if R wins, X4 if memory/recall fails, otherwise data and optimization. P, 1.5B positions at 2K each unless noted; A comparison assumes the same seed and filtered data. For slower arms report actual matched-FLOP prefix and paid-time performance. A row with h hours for 1.5B needs `500,000/h` positions/s before reserve.

| Rank | Change only | GPU h | ₹ | Disproof / promotion |
|---|---|---:|---:|---|
| X1 | R second query from X, not H; same residual and bank | L 22.5 | 1,282.50 | if within 1 pp of R on binding and within 0.3% BPB, no evidence for refinement |
| X2 | W bridge replaced by full tied block run local then wide, distinct KV for each, FFN twice | L 27 | 1,539 | P ~0.775G train at 2K; require ≥1% BPB or ≥4 pp task gain per dollar vs R, <15% latency regression |
| X3 | Untie R second Q/O only (+2.36M) | L 22.5 | 1,282.50 | if ≥0.5% BPB or ≥3 pp better at equal cost, sharing is capacity-limited |
| X4 | Replace six odd W local layers by Gated DeltaNet, 12 heads ×64, short conv 4, keep two wide sites; reduce FFN to 1,408 in replaced layers | L 30 | 1,710 | ≥3 pp conflict recall gain, BPB within 0.5%, step time ≤1.25× W; reject if fused path or reset parity missing |
| X5 | R, paired binding swaps in place of unpaired procedural examples, CE only; hold marginal facts fixed | L 22.5 | 1,282.50 | ≥3 pp both-correct gain on unseen grammars and positive real-code transfer, no >0.3% BPB loss |
| X6 | R, second-target CE weight 0.2 on uniform 1/8 positions, extra d×d transform and tied logits, no gold future input | L 25 | 1,425 | ≥0.5% BPB or ≥2 pp code gain at fixed FLOPs; discard head unless verified speculation improves latency ≥10% |
| X7 | AdamW vs RMS-matched Muon hidden matrices, W; each 3×50M independent LR brackets +1.35B fresh at winner | L 45 | 2,565 | ≥10% fewer billed hours to common BPB, no domain regression >0.5%; include optimizer step time |
| X8 | W trained longer vs A4 to remove compute confound, ~1.562B with rescaled LR phases | L 25 | 1,425 | R must retain A4 gain; otherwise spend savings on tokens |
| X9 | X5 with paired hinge term and charged foil passes | L 30 | 1,710 | ≥2 pp above X5 on both-correct and positive real-code transfer per dollar; if not, keep CE |
| X10 | Common eval replay, ≤40M scored + ≤150k generated | L 10 | 570 | no adoption on synthetic-only improvement |

**X = 259.5 L h, ₹14,791.50 GPU + ₹1,710 allowance = ₹16,501.50.** X4 assumes full-width Q/K/V, output gate and output projection, two 12-channel control maps, depthwise conv on Q/K/V. Extra per replacement ≈`5×768² + 2×768×12 + 3×768×4 − 1,474,560 − 3×768×640 = 27,648` before small gains; verify within 2% of W. Match X7 learning-rate brackets as 0.5/1/2× the AdamW peak and 0.5/1/2× the Muon rate chosen to match initial update RMS. Defer MoE/MoR until expert kernels and a capacity-matched dense control fit; defer BLT until offline bytes/patch clear the [break-even](report.md). FP8 is a throughput screen in C/D preflight, not assumed training. No NVFP4 run.

### C, E, D and S — conditional scale-up

| Rank | Hypothesis / fixed control | Positions or cap | GPU h | ₹ GPU | Gate |
|---|---|---|---:|---:|---|
| C0 | M LR brackets, BF16 vs FP8 replay, memory and interruption check | ≤180M total: 3×40M LR, 40M FP8, 20M stress | L 10 | 570 | finite, fit, sustained 24M/h; keep BF16 unless FP8 ≥15% faster and ≤0.3% BPB drift, no clipping anomalies |
| C1 | Strongest simple control M (W or D) | 4B, 85/10/5% at 2/4/8K | L 200 | 11,400 | beat P on macro BPB by ≥3% and report same-budget smaller-model curve |
| C2 | B survivor M vs C1, same stream and seed | 4B, same mix | L 200 | 11,400 | retain B gates, beat control on correct answers/$ or match quality while cutting measured 8K KV ≥50% vs D |
| C3 | Qualification at 8K, throughput and Q4 | ≤40M scored, ≤150k generated | L 10 | 570 | 8K multi-key ≥80%, no >5 pp drop vs 2K on matched tracing, ≤10% slower decode than W if tested; otherwise cap context |
| E | [Embedding pilot](embedding.md), own P branch; static vs refreshed negatives | ≤100M optimizer positions including adaptation; mining/teacher/eval separate | L 24 | 1,368 | +2 pp nDCG@10 vs static, recall and safety gates in E plan |
| D0 | Random 2B, 3 LR brackets, BF16 fit through 32K, dispatch and restore | ≤90M aggregate | G 6 | 1,425 | ≤85% VRAM and weighted ≥24M/h; no credit release before repricing |
| D8 | Undertrained **pilot**, includes D0 in stage total below | 8B per proposal + 10h eval | G 400 + 10 | 97,375 | review at 0.5/2/4B; stop if no plausible BPB crossover vs M at 4B, unstable, or over cap |
| D40 | **Alternative** funded pretrain, includes D0 in stage total below | 40B + 34h eval | G 2,000 + 34 | 483,075 | same early stops; review marginal dev BPB and task gains every 4B; stop after two intervals <0.2% gain and no task gain |
| S1 | Qwen3-8B verified explanations vs procedural data | ≤2M teacher outputs, ≤4M prompt tokens | G 7 | 1,662.50 | require ~100 output/s batched incl. prefill before reserve, ≥50% accepted by tokens; else use procedural only |
| S2 | 2B SFT, two matched branches without/with teacher substitutions | 2 × 20M consumed | G 3 | 712.50 | retain teacher only for ≥2 pp verified gain, no direct regression >1 pp |
| S3 | Compare modes, stops, precision, real prompts | ≤1M generated, ≤10M prompt positions | G 10 | 2,375 | ≥98% nonempty final, ≤1% loop rate, ≤2 pp Q4 loss; default direct unless worked wins at equal latency |

**C = 420 L h + $28 overhead; E = 24 L h + $5.60. D8 = 416 G h + $60 or D40 = 2,040 G h + $200. S = 20 G h + $5.** D8 and D40 are **not additive**; budgets assume separate up-front choices, not free extension after pilot decay. If C chooses W over D, remeasure the W schedule. If only D survives, reprice its long-context FLOPs before considering scale. The 2B baseline is analytical; no hidden second 2B run.

For D8/D40 reserve evaluation at ≥50 generated tokens/s and ≥2k prompt positions/s, initially ≤0.5M/5M and ≤2M/20M generated/prompt respectively, rest for cache tests and scoring. For L evaluation caps assume ≥5k scored/s and ≥30 generated/s; pare back generation before reducing paired comparisons. S3 is a stratified pilot, not full historical 32K-cap replication. At each extension gate use near, middle and far keys, code and aggregation, lengths counted **including answer**. Require ≥80% multi-key exact, ≤5 pp matched tracing drop vs 2K and ≤1% short BPB loss; for 32K separately require ≥75% on >16K-distance keys. Otherwise stop advertising longer lengths. Use fixed dev tasks; final test once per selected release.

D8 can screen 64 multi-question prompts per length (2K through 32K sum to 63,488 positions, so ≤4.07M prompt tokens total); this is **not** full qualification. D40 permits 256 per length (~16.25M). Cluster by independent prompt, not embedded question. Require a lower 95% bound above the recall floor to claim a length, not just a favorable point estimate. Keep unqualified lengths experimental. A completion or recall failure is a separate veto even if BPB improves.

## 3. Credit decisions

Each stage is incremental. Project allowances are hard envelopes for AWS-side CPU filtering/tokenizer work, EBS/S3, requests, logging and transfer, not price quotations. For planning, reserve $0.03/GB-month object storage and $0.10/GB-month block storage, check [S3](https://aws.amazon.com/s3/pricing/) and [EBS](https://aws.amazon.com/ebs/pricing/) region rates. Example A: 40 GB-month objects + 10 GB-month volumes leaves $5.80 for preprocessing and requests; D40: 1,500 + 200 respectively leaves $135. Prefer same-region streaming, no public egress, bounded scratch, delete obsolete project artifacts per retention policy. If rights-cleared data preparation cannot fit, reduce scope; large crawling, third-party fees, labor and uncovered tax are not funded.

| Increment | L h / G h | USD incl. allowance | ₹ | % of $7,900 | $70 months |
|---|---:|---:|---:|---:|---:|
| A | 98 / 0 | 66.80 | 6,346 | 0.85 | 0.95 |
| B | 120 / 0 | 84 | 7,980 | 1.06 | 1.20 |
| X optional | 259.5 / 0 | 173.70 | 16,501.50 | 2.20 | 2.48 |
| C | 420 / 0 | 280 | 26,600 | 3.54 | 4.00 |
| E | 24 / 0 | 20 | 1,900 | 0.25 | 0.29 |
| D8 incl. D0 | 0 / 416 | 1,100 | 104,500 | 13.92 | 15.71 |
| D40 incl. D0 | 0 / 2,040 | 5,300 | 503,500 | 67.09 | 75.71 |
| S | 0 / 20 | 55 | 5,225 | 0.70 | 0.79 |

| Cumulative decision | GPU h L / G | USD | ₹ | Credit % | Months |
|---|---:|---:|---:|---:|---:|
| Minimal A | 98 / 0 | 66.80 | 6,346 | 0.85 | 0.95 |
| A+B | 218 / 0 | 150.80 | 14,326 | 1.91 | 2.15 |
| A+B+E | 242 / 0 | 170.80 | 16,226 | 2.16 | 2.44 |
| **Recommended ceiling A+B+C+E** | 662 / 0 | 450.80 | 42,826 | 5.71 | 6.44 |
| Same + all X | 921.5 / 0 | 624.50 | 59,327.50 | 7.91 | 8.92 |
| Recommended + D8 + S | 662 / 436 | 1,605.80 | 152,551 | 20.33 | 22.94 |
| Recommended + D40 + S | 662 / 2,060 | 5,805.80 | 551,551 | 73.49 | 82.94 |

Even without X the last two exceed sustainable funds by **$275.80 / $4,475.80**. Do not consume baseline credits without a separate decision. If GPU hours double at fixed prices and allowances, recommended is $848, funded path $11,353. Combined 25% higher prices and 25% lower throughput multiply GPU spend by 1.67. Recheck allowance duration too. At 2,040 G hours the reference needs 85 continuous days, ~113 days at 75% availability; plan months before expiry, not a July launch.

### Spot survival protocol

Budget by cumulative billed hours and dollars, reconcile daily; alert at 50/75/90%, stop scheduling at 90% pending forecast, leave room for final saves. Pause on repeated capacity loss; no extra parallel runs. At optimizer boundaries persist model, optimizer/master, scheduler and precision scales, RNGs, consumed positions, sampler/shard offsets, packer carry, tokenizer/config and code revisions. Write versioned shards with checksums then publish a completion manifest last in same-region S3. Keep two verified generations plus one milestone. Test termination mid-write and restore from prior complete step; confirm next IDs, LR and replay loss. Avoid relying on ephemeral NVMe.

Start at 20 min cadence on P/M, 30 min on target. [AWS interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html) are best effort; typically two minutes for stop/terminate, not a guaranteed flush interval. On notice stop intake, save only if safe. Target checkpoint excluding gradients ~14 bytes/parameter ≈28.2 GB; at assumed 250 MB/s that's ~113 s before serialization, so rely on periodic saves. At one interruption per 8 productive hours, 15 min expected replay plus 10 min restart costs ~5.2%; 113 s every 30 min adds ~6.3%. Measure both; if reserve breaks, lengthen cadence only after re-estimating expected replay, or pause. Jobs use short-lived AWS roles, no credentials in checkpoints.

## 4. AWS-only sponsorship queue

Check the **original award type and face value**, not just remaining balance. Do not budget awards, assume stacking, or count advertised maxima as typical. Ask for an itemized compute allocation, include the public J4-B evaluation, planned negative results, $450.80 proxy package, measured tokens/$ and the conditional $5,300 scale gate.

1. [AWS Activate Portfolio](https://aws.amazon.com/startups/credits/) — best fit if Pinout is a qualifying pre-Series-B startup with an Activate Provider Org ID, paid-tier account, <10 years old and requesting a higher tier than previous Activate awards. Up to **$200,000**, no published median here. Seek a legitimate incubator introduction; verify incremental eligibility, recency and company website against [AWS guidance](https://aws.amazon.com/aws-startups/learn/everything-you-need-to-know-about-aws-activate-credits/).
2. [Activate Founders](https://aws.amazon.com/startups/credits/) — self-funded, first-time eligible startup with working site; starts **$1,000**, select participants up to **$5,000**. High fit only if today's credits are unrelated and terms allow; skip if already funded through Activate.
3. [AWS Cloud Credits for Open Source](https://aws.amazon.com/blogs/opensource/aws-cloud-credits-for-open-source-projects-affirming-our-commitment/) — actively maintained OSI-licensed community project, not dominated by one vendor or VC-funded. No standard award stated. Conditional fit for independently governed evaluation/serving tooling, weak for a single-vendor model. Form and submission address in link; monthly review, no December issuance per post.
4. [AWS Cloud Credit for Research](https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/) — full-time faculty/research staff or enrolled graduate/postgraduate/PhD students at accredited institutions; students up to **$5,000**, faculty/staff uncapped, not guaranteed. 90–120 day typical review. Not an independent-lab entitlement: propose a genuine institution-led public benchmark/tool collaboration, institution controls award. EC2 Spot eligible.
5. [AWS Generative AI Accelerator](https://aws.amazon.com/aws-startups/learn/the-2025-aws-generative-ai-accelerator-40-startups-shooting-for-the-stars/) — watch for a new call. The **2025** global cohort selected 40 technically ready startups, including Indian teams, up to **$1M** credits; historical, not an open application claim. Low odds without product traction. [Post-Portfolio AI support](https://aws.amazon.com/startups/credits/) is invitation-only via account manager, not a separate guaranteed grant.
