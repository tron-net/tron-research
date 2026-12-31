# Round 16 · Teach, interrupt, recall and correct

**Use the 400k checkpoint for the demo.** It scored 99.1% immediately and after 10,000 unrelated events. A single correction after that gap changed the answer successfully in 98.1% of cases. It recalled 99.3% of 128 distinct one-shot tasks, the largest set tested. All save/reload checks preserved the predicted answer.

The result depends on enough memory rows for this vocabulary. At 400k every two-token name has a unique address and the bank uses 90,112 bytes. At 200k two names share each row. Recall there fell from 99.1% to 10.2% over 10k events. Keeping distractors in disjoint rows restored 99.1% at that gap. For a 200k query the probability of avoiding the other name for 1,000 mixed events is only (254/255)¹⁰⁰⁰ ≈ 2%. This sweep changes both parameter count and bank size, so it cannot attribute retention to parameter count alone.

**Corrections and retention diverged.** At 200k, additive writes retained 68.5% after 1k mixed events versus 15.7% with corrective writes. But immediately after teaching, one correction succeeded 7.4% of the time with additive writes versus 73.1% with corrective writes. The additive model still gave the old answer 81.5% of the time. Muting feedback cut immediate recall from 99.1% to 85.2%. Disabling writes left 17.6%. The paired differences below use each seed's ablated score minus its intact score.

For an informal capacity threshold of at least 90% mean accuracy, 50k and 100k did not clear the first two-task test. The 200k model cleared 16 tasks and the 400k model cleared all 128. Only half the rows are reachable by the held-out parity split. At 128 tasks the 200k model has two held-out names per reachable row.

## Try it

Run `source .venv/bin/activate && python -m tron3.teach`. I verified the following session on the selected 400k seed 16 checkpoint. The four queries returned blue, yellow, gold and yellow.

```text
moon = blue
sun = yellow
this is an unrelated line of words
? moon
? sun
moon = gold
? moon
? sun
/quit
```

## Comparison and scope

At 10k events the 400k full-context transformer achieved 14.8%, the GRU 13.0% and the eight-event transformer 9.3%. At smaller sizes Tron also fell near chance at 10k. At 50k and 100k both transformers had higher immediate mean recall than Tron. These comparisons apply to this short training budget and structured vocabulary. Full context was trained on eight events and evaluated far beyond that length.

The CPU sweep took about nine minutes including the second interference condition, with up to four single-threaded jobs at once and CUDA hidden. The longest recorded job took 42.7 seconds. Each table shows percentages with 95% t interval half-widths across three seeds unless labelled otherwise. The 100k probe uses just nine decisions. See the protocol below for sample counts and assumptions.

## Recall by gap and one-event correction at 10k

| Params | Model | 0 | 100 | 1000 | 10000 | New | Old | Bytes at 10k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 49992 | tron | 61.1 ± 30.1 | 29.6 ± 14.4 | 12.0 ± 4.0 | 11.1 ± 20.7 | 44.4 ± 42.0 | 8.3 ± 12.0 | 4096 |
| 49859 | gru | 34.3 ± 19.9 | 24.1 ± 10.5 | 18.5 ± 10.5 | 14.8 ± 21.1 | 11.1 ± 18.3 | 18.5 ± 14.4 | 292 |
| 49968 | window | 77.8 ± 6.9 | 13.9 ± 13.8 | 11.1 ± 12.0 | 9.3 ± 10.5 | 57.4 ± 15.9 | 5.6 ± 12.0 | 512 |
| 49968 | full | 77.8 ± 6.9 | 49.1 ± 22.2 | 21.3 ± 27.9 | 14.8 ± 21.1 | 13.9 ± 18.3 | 14.8 ± 21.1 | 640512 |
| 100104 | tron | 74.1 ± 49.0 | 37.0 ± 22.2 | 13.0 ± 10.5 | 16.7 ± 6.9 | 63.9 ± 24.9 | 5.6 ± 6.9 | 10240 |
| 100067 | gru | 32.4 ± 10.5 | 13.0 ± 24.2 | 10.2 ± 17.4 | 10.2 ± 21.1 | 13.0 ± 31.9 | 11.1 ± 24.9 | 484 |
| 100000 | window | 84.3 ± 15.9 | 12.0 ± 10.5 | 12.0 ± 4.0 | 6.5 ± 8.0 | 61.1 ± 6.9 | 2.8 ± 0.0 | 512 |
| 100000 | full | 84.3 ± 15.9 | 60.2 ± 21.1 | 22.2 ± 13.8 | 11.1 ± 20.7 | 13.0 ± 4.0 | 12.0 ± 17.4 | 640512 |
| 200064 | tron | 99.1 ± 4.0 | 68.5 ± 4.0 | 15.7 ± 17.4 | 10.2 ± 8.0 | 80.6 ± 18.3 | 2.8 ± 6.9 | 28672 |
| 199680 | gru | 26.9 ± 26.1 | 13.9 ± 18.3 | 11.1 ± 6.9 | 9.3 ± 4.0 | 10.2 ± 14.4 | 11.1 ± 6.9 | 768 |
| 199920 | window | 86.1 ± 6.9 | 14.8 ± 10.5 | 11.1 ± 13.8 | 9.3 ± 4.0 | 64.8 ± 17.4 | 4.6 ± 4.0 | 512 |
| 199920 | full | 86.1 ± 6.9 | 59.3 ± 4.0 | 25.0 ± 12.0 | 18.5 ± 4.0 | 16.7 ± 6.9 | 18.5 ± 4.0 | 640512 |
| 400008 | tron | 99.1 ± 4.0 | 99.1 ± 4.0 | 99.1 ± 4.0 | 99.1 ± 4.0 | 98.1 ± 4.0 | 0.0 ± 0.0 | 90112 |
| 400192 | gru | 36.1 ± 13.8 | 17.6 ± 19.9 | 5.6 ± 6.9 | 13.0 ± 8.0 | 17.6 ± 24.2 | 16.7 ± 18.3 | 1184 |
| 400000 | window | 77.8 ± 18.3 | 12.0 ± 10.5 | 12.0 ± 21.1 | 9.3 ± 4.0 | 50.9 ± 31.9 | 8.3 ± 13.8 | 512 |
| 400000 | full | 77.8 ± 18.3 | 51.9 ± 17.4 | 17.6 ± 10.5 | 14.8 ± 8.0 | 19.4 ± 6.9 | 14.8 ± 8.0 | 640512 |
| 200064 | add | 100.0 ± 0.0 | 92.6 ± 4.0 | 68.5 ± 15.9 | 34.3 ± 10.5 | 13.9 ± 0.0 | 32.4 ± 10.5 | 28672 |
| 200064 | mute | 85.2 ± 8.0 | 58.3 ± 18.3 | 13.9 ± 12.0 | 7.4 ± 4.0 | 68.5 ± 4.0 | 6.5 ± 10.5 | 28672 |
| 200064 | off | 17.6 ± 17.4 | 17.6 ± 17.4 | 17.6 ± 17.4 | 17.6 ± 17.4 | 12.0 ± 8.0 | 17.6 ± 17.4 | 28672 |

## 200k ablations relative to intact Tron in percentage points

| Change | Recall at 0 | Recall at 1k | Recall at 10k | New at 0 | Old at 0 | New at 10k |
| --- | --- | --- | --- | --- | --- | --- |
| add | 0.9 ± 4.0 | 52.8 ± 24.9 | 24.1 ± 14.4 | -65.7 ± 40.4 | 69.4 ± 36.5 | -66.7 ± 18.3 |
| mute | -13.9 ± 6.9 | -1.9 ± 8.0 | -2.8 ± 6.9 | -7.4 ± 28.7 | -1.9 ± 17.4 | -12.0 ± 14.4 |
| off | -81.5 ± 21.1 | 1.9 ± 17.4 | 7.4 ± 10.5 | -61.1 ± 24.9 | 5.6 ± 6.9 | -68.5 ± 10.5 |

## Capacity by number of distinct tasks

| Size | Model | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50000 | tron | 51.4 ± 21.5 | 50.7 ± 18.2 | 44.4 ± 22.0 | 41.0 ± 13.3 | 31.5 ± 6.6 | 24.2 ± 8.3 | 19.1 ± 0.6 |
| 50000 | gru | 22.2 ± 12.0 | 20.8 ± 22.6 | 15.6 ± 6.8 | 16.1 ± 10.1 | 13.4 ± 5.2 | 14.1 ± 5.4 | 13.3 ± 1.4 |
| 50000 | window | 65.3 ± 12.0 | 65.3 ± 18.2 | 61.5 ± 2.6 | 37.8 ± 11.7 | 25.2 ± 4.3 | 19.1 ± 2.8 | 16.3 ± 2.0 |
| 50000 | full | 65.3 ± 12.0 | 65.3 ± 18.2 | 61.5 ± 2.6 | 54.3 ± 6.1 | 43.5 ± 2.8 | 34.4 ± 1.9 | 25.5 ± 1.1 |
| 100000 | tron | 69.4 ± 68.9 | 68.8 ± 51.0 | 68.1 ± 47.0 | 65.1 ± 37.8 | 54.3 ± 29.8 | 40.2 ± 18.3 | 27.3 ± 8.9 |
| 100000 | gru | 31.9 ± 15.8 | 23.6 ± 7.9 | 19.4 ± 10.5 | 17.5 ± 7.1 | 15.1 ± 5.5 | 12.9 ± 4.0 | 13.0 ± 2.3 |
| 100000 | window | 75.0 ± 10.4 | 69.4 ± 3.0 | 67.7 ± 2.6 | 37.7 ± 4.0 | 26.9 ± 3.0 | 19.6 ± 2.8 | 16.6 ± 0.7 |
| 100000 | full | 75.0 ± 10.4 | 69.4 ± 3.0 | 67.7 ± 2.6 | 58.0 ± 8.2 | 47.0 ± 7.7 | 38.9 ± 1.6 | 29.9 ± 5.9 |
| 200000 | tron | 95.8 ± 10.4 | 94.4 ± 10.8 | 93.4 ± 8.3 | 93.1 ± 5.2 | 86.5 ± 2.4 | 76.0 ± 4.1 | 53.3 ± 5.1 |
| 200000 | gru | 25.0 ± 27.4 | 21.5 ± 10.8 | 17.4 ± 8.3 | 14.2 ± 5.2 | 14.5 ± 1.9 | 13.1 ± 0.4 | 13.1 ± 2.1 |
| 200000 | window | 79.2 ± 17.9 | 72.9 ± 0.0 | 73.6 ± 5.4 | 39.4 ± 6.5 | 26.7 ± 7.1 | 19.5 ± 0.7 | 16.4 ± 1.6 |
| 200000 | full | 79.2 ± 17.9 | 72.9 ± 0.0 | 73.6 ± 5.4 | 61.1 ± 4.2 | 48.1 ± 10.7 | 41.8 ± 6.1 | 32.4 ± 8.5 |
| 400000 | tron | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.8 ± 0.7 | 99.6 ± 1.3 | 99.3 ± 2.2 | 99.3 ± 2.2 |
| 400000 | gru | 36.1 ± 12.0 | 27.8 ± 10.8 | 18.1 ± 5.4 | 17.9 ± 6.1 | 15.2 ± 1.9 | 15.0 ± 1.5 | 13.4 ± 1.9 |
| 400000 | window | 61.1 ± 23.9 | 63.9 ± 26.6 | 60.8 ± 12.0 | 33.7 ± 11.2 | 23.5 ± 11.0 | 18.1 ± 2.3 | 15.6 ± 4.1 |
| 400000 | full | 61.1 ± 23.9 | 63.9 ± 26.6 | 60.8 ± 12.0 | 51.9 ± 10.8 | 43.6 ± 19.4 | 33.9 ± 15.5 | 28.5 ± 13.3 |
| 200000 | add | 95.8 ± 10.4 | 94.4 ± 10.8 | 93.7 ± 9.0 | 92.9 ± 6.1 | 84.8 ± 4.9 | 72.7 ± 6.4 | 48.2 ± 8.4 |
| 200000 | mute | 77.8 ± 23.9 | 81.2 ± 13.7 | 80.9 ± 14.3 | 76.9 ± 10.9 | 72.0 ± 4.2 | 65.0 ± 2.3 | 45.9 ± 4.3 |
| 200000 | off | 13.9 ± 6.0 | 13.2 ± 3.0 | 12.5 ± 4.5 | 11.8 ± 3.7 | 11.5 ± 2.0 | 12.8 ± 0.7 | 12.4 ± 2.0 |

## Tron by family and shots

| Size | Model | Gap | map | preference | conditional | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50000 | tron | 0 | 63.9 ± 43.1 | 75.0 ± 62.1 | 44.4 ± 12.0 | 63.0 ± 15.9 | 63.0 ± 57.5 | 63.0 ± 42.2 | 55.6 ± 47.8 |
| 50000 | tron | 10000 | 13.9 ± 23.9 | 8.3 ± 20.7 | 11.1 ± 23.9 | 18.5 ± 42.2 | 3.7 ± 15.9 | 7.4 ± 15.9 | 14.8 ± 15.9 |
| 100000 | tron | 0 | 88.9 ± 31.6 | 86.1 ± 31.6 | 47.2 ± 86.2 | 59.3 ± 84.3 | 74.1 ± 42.2 | 85.2 ± 31.9 | 77.8 ± 55.2 |
| 100000 | tron | 10000 | 13.9 ± 12.0 | 25.0 ± 20.7 | 11.1 ± 23.9 | 18.5 ± 57.5 | 14.8 ± 15.9 | 11.1 ± 27.6 | 22.2 ± 47.8 |
| 200000 | tron | 0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 97.2 ± 12.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 96.3 ± 15.9 | 100.0 ± 0.0 |
| 200000 | tron | 10000 | 13.9 ± 23.9 | 8.3 ± 0.0 | 8.3 ± 0.0 | 3.7 ± 15.9 | 14.8 ± 31.9 | 11.1 ± 27.6 | 11.1 ± 47.8 |
| 400000 | tron | 0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 97.2 ± 12.0 | 100.0 ± 0.0 | 96.3 ± 15.9 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| 400000 | tron | 10000 | 100.0 ± 0.0 | 100.0 ± 0.0 | 97.2 ± 12.0 | 100.0 ± 0.0 | 96.3 ± 15.9 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| 200000 | add | 0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 |
| 200000 | add | 10000 | 30.6 ± 63.2 | 33.3 ± 20.7 | 38.9 ± 23.9 | 25.9 ± 15.9 | 18.5 ± 31.9 | 29.6 ± 15.9 | 63.0 ± 15.9 |
| 200000 | mute | 0 | 100.0 ± 0.0 | 58.3 ± 20.7 | 97.2 ± 12.0 | 81.5 ± 15.9 | 88.9 ± 27.6 | 81.5 ± 15.9 | 88.9 ± 27.6 |
| 200000 | mute | 10000 | 11.1 ± 31.6 | 5.6 ± 23.9 | 5.6 ± 12.0 | 7.4 ± 31.9 | 7.4 ± 15.9 | 11.1 ± 27.6 | 3.7 ± 15.9 |
| 200000 | off | 0 | 13.9 ± 23.9 | 30.6 ± 23.9 | 8.3 ± 35.9 | 7.4 ± 15.9 | 25.9 ± 42.2 | 14.8 ± 15.9 | 22.2 ± 27.6 |
| 200000 | off | 10000 | 13.9 ± 23.9 | 30.6 ± 23.9 | 8.3 ± 35.9 | 7.4 ± 15.9 | 25.9 ± 42.2 | 14.8 ± 15.9 | 22.2 ± 27.6 |

## Separate one-shot probe at 100k

| Size | tron | gru | window | full |
| --- | --- | --- | --- | --- |
| 50000 | 11.1 ± 47.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 11.1 ± 47.8 |
| 100000 | 11.1 ± 47.8 | 11.1 ± 47.8 | 0.0 ± 0.0 | 11.1 ± 47.8 |
| 200000 | 11.1 ± 47.8 | 11.1 ± 47.8 | 0.0 ± 0.0 | 11.1 ± 47.8 |
| 400000 | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 11.1 ± 47.8 |

## Disjoint-row control at 10k

| Size | Tron | GRU | Window | Full |
| --- | --- | --- | --- | --- |
| 50000 | 61.1 ± 30.1 | 20.4 ± 32.6 | 7.4 ± 8.0 | 13.0 ± 22.2 |
| 100000 | 74.1 ± 49.0 | 11.1 ± 24.9 | 13.0 ± 4.0 | 13.9 ± 12.0 |
| 200000 | 99.1 ± 4.0 | 13.9 ± 12.0 | 7.4 ± 14.4 | 14.8 ± 4.0 |
| 400000 | 99.1 ± 4.0 | 13.9 ± 6.9 | 13.9 ± 13.8 | 20.4 ± 15.9 |

## How to read the tables

Values are percent correct ± the half-width of a two-sided 95% Student t interval over three independent seeds (16, 116, 216, df 2). I averaged decisions within each seed first. Intervals are unclipped and can extend outside 0–100. With three seeds they are noisy, and zero width means identical seed scores. Chance is 12.5%. Each main recall cell pools 108 decisions across seeds, three task families, four shot counts and three repetitions. Per-family and per-shot cells pool 36 and 27 decisions respectively. The 100k probe has just nine decisions per model and size, one per family per seed, all one-shot.

The model receives a sequence of eight-token events. A marker appears at offset zero or one, followed by a two-token name, two candidate symbols, feedback and a condition bit. A random filler appears before or after the phrase. Every network sees the absolute token positions as one-hot inputs, including the filler, distractor candidate and random query candidates. Event boundaries and marker vocabulary are given. Tron also uses the marker to hash the next two tokens to a memory row. This is an architectural advantage. The experiment does not test learning the parser, free text understanding or discovery of an unseen algorithm.

- **Mapping** teaches an arbitrary output symbol for a new name. The example carries a distractor after the answer.
- **Preference** teaches the rewarded choice. A random feedback bit identifies which of two distinct candidates won. The query contains neither a reliable candidate nor the winning position.
- **Conditional** teaches a base output with the bit clear. At test the bit is set and the correct answer swaps adjacent symbol IDs (XOR 1). The transformation is shared across names and seen during meta-training. The name and its base output form the new task.

Training uses only the 128 names whose token sum is even. Test names have odd sums. Training histories contain eight events with the final target occurrence at a random position and possible earlier, conflicting demonstrations. At evaluation the last 1, 2, 4 or 8 events teach the new name. Earlier events in that block are unrelated. Gaps count whole intervening events. Queries read independent snapshots without updating them. At each gap the benchmark serializes state with torch.save, reloads it and repeats the query. It then applies one demonstration with a different answer to the restored copy. **New** and **Old** measure the fractions predicting the replacement and the original answer after this correction. Other answers count against both. Capacity uses 12 independent permutations per seed with one example per distinct name. Every taught name is queried independently after the last example.

The main mixed stream draws each interfering name uniformly from all 255 other names. A separate control draws from 32 training names. Their parity places them in rows disjoint from the held-out names at every tested size. The two conditions share the initial history, queries, corrections and non-name tokens. This isolates the role of address collisions. At 256 rows each possible name has a unique address. At 32, 64 and 128 rows there are respectively 7, 3 and 1 other names per row. Even perfect learned writes cannot preserve every answer in a row that receives conflicting writes.

## Models and compute

Tron uses round 15's affine corrective write. A learned vector gain blends the old row with a learned value. The dense encoder reads the raw event and the decoder reads the selected row plus the query. Training evaluates the exact final row via suffix products. Inference materializes the whole bank and applies all updates in chronological order, grouped by row in blocks of at most 512 events. All parameters are frozen for teaching, interference, reload, correction and capacity. **add** removes the decay of the previous row, **mute** sets the feedback token to zero, and **off** disables all bank writes. These are interventions on the same trained checkpoint.

The GRU stores one hidden vector. Both transformers have one pre-norm, four-head block and sinusoidal positions. Only the independent query outputs are computed. Each query attends to itself and all available events. With one block this is the final query of a causal transformer. The window model retains eight events by design. Both transformers have the same training context and differ only once history exceeds eight events. Full attention stores the raw token history and recomputes projections. State counts are tensor payload per stream, excluding weights, allocator, serialization headers and temporary workspaces. Full history uses 64 bytes per event (640,512 bytes after the teaching block plus 10k events, 6,400,064 in the separate 100k probe). Window state stays at 512 bytes after eight events.

All arms use 640 AdamW steps at 0.003 with gradient norm clipped at 1. For a nominal P parameters, the budget is 640 × 24 × 40 × P estimated matrix FLOPs. Targets are 30.72, 61.44, 122.88 and 245.76 GFLOPs. The driver rounds cumulative complete episode counts to match the budget within 0.01%. Model counts differ from nominal by under 0.5%. The estimator counts multiply-add as two FLOPs, weight and activation gradients where applicable, and query attention products. It excludes elementwise operations, scans, optimizer work and evaluation. Matching this estimate permits different batch sizes. No records were cut to fit a compute budget. All sizes fit the CPU schedule. The four sizes cover an eightfold range, so the results say little about million-parameter models.

## Reproduction

From the repository root with the local environment active, run the following commands. The first pass saves Tron checkpoints and measures disjoint interference. The second reuses the checkpoints and deterministically repeats the controls' meta-training for mixed interference and the 100k probe. Output is resumable per model, size and seed.

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m bench3.round16
python -m bench3.stress16
python -m bench3.report16
python -m tron3.teach
```

The directory `runs/slate-v4/tron-r16-cpu/` contains the disjoint control, with the main results in `mixed/`. Each has per-job JSONL and a `summary.jsonl` with seed means and interval endpoints in fractions or bytes. The 100k rows only measure recall and state. The best checkpoint uses immediate validation on 192 separately seeded episodes per candidate, breaking ties by size order then seed order. The interactive session stores key and value vocabularies separately. It uses the learned memory for associations. Each unrelated word becomes a distractor event via a deterministic hash into the training vocabulary. It supports 128 keys and eight distinct output symbols.

The unlaunched `runs/slate-v4/l4_round16.sh` uses 1,600 steps and eight repetitions with mixed interference through 10k. It resumes completed jobs and limits a launch to 3,550 seconds plus 20 seconds for shutdown. Completion time on an L4 is unmeasured.
