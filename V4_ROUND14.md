# Round 14: implementation in progress

Round 14 is **not ready for an L4 run**. No model was trained and no language, mindbench, throughput, memory, leakage-rate, or GPU result was measured in this pass. There is no `l4_round14.sh` yet; running round 13's launcher would not perform this experiment.

## Implemented

- `bench3/episodes14.py` builds deterministic token-only recall, correction, few-example left/right rule, composition, and interference examples. The requested gap is exactly the number of supplied distractor tokens. These are synthetic templates with supplied distractor text, not data-extracted fact episodes. The interference case tests A after B; it does **not** yet measure the complete A/B/A curve.
- `bench3/meta14.py` applies answer-only cross entropy across chunks. `tron3.reader.Reader` carries its plastic bank with its computation graph between chunks, so answer loss can reach earlier writes. Plane carries still detach. The objective does not yet mix web or chat batches, schedule long gaps, checkpoint, or train a matched control.
- `Reader` can project only specified output positions during training. This preserves all state updates and avoids the tied vocabulary projection for unscored distractors. The equivalent full-output and selected-output CPU losses and gradients agree in the test; no speedup has been measured.
- `bench3/mind14.py` scores exact target tokens including end-of-turn, reporting counts and marking gaps at least as long as the configured context. It is a building block, not the requested full mindbench.
- The session test checks that an interleaved second user's state does not change a first user's output, and that forgetting resets that user. This is one structural CPU check, **not** a measured 0% behavioral leakage rate.

## CPU verification

`tests/test_round14.py` checks a nonzero gradient from a later answer through the earlier memory bank and encoder, output-head and gradient equivalence, episode shifting and exact distractor lengths (including 8,192), exact-answer scoring, and session isolation/reset. The original tests are also run with `unittest discover`.

## Required before the one unattended L4 run

Implement the shared mixed web/chat/memory training stream and replayable resumable driver; train two seeds per arm with parameter and **executed** FLOP accounting; implement the remaining probes, per-seed aggregation, language and latency/memory measurements, incremental metrics, five-minute restartable checkpoints, samples, and generated verdict. Match the transformer fairly, including any recomputation of its context and the effects of answer-only losses on backward compute. The 4-hour L4 budget and resource use remain unverified. The script must refuse overwrite, support resume, fail loudly, and use the requested paths before it is safe to launch.
