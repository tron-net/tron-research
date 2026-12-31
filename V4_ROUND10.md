# Round 10 — learning during a stream

**On both CPU seeds, tronMind answered 224 of 294 fact questions beyond
the transformer's 32-ID context.** Plain transformer answered 10 on each
seed. With writes disabled, tronMind answered 9 and 0. The most important
qualification is that a hand-written input filter identifies relations
and binding positions. This tests learning new associations under a known
grammar. It leaves open whether a field can discover those relations in
ordinary prose. The earlier 20M BPB crossover remains unresolved.

## Try the trained field

From the repository root, the CPU run produces six JSON records and six
local weight files. The JSON is also checked in under
[`runs/slate-v4/mind-r10`](runs/slate-v4/mind-r10). Weights stay local.

```bash
.venv/bin/python -m mind.run --out runs/slate-v4/mind-r10
.venv/bin/python -m mind.chat runs/slate-v4/mind-r10/tronMind-101.pt <<'END'
hey Tron, how are you?
Zorvi lives in Pellam.
Where does Zorvi live?
Name3 is friends with Zorvi.
Where does the friend of Name3 live?
Zorvi lives in Town7.
Where does Zorvi live?
END
```

I observed `I am well.`, `Pellam`, `Pellam`, then `Town7`. Statements
are silent. A session starts with empty fast state. Use one sentence per
line. Atomic names are Zorvi and Name1 through Name95, towns are Pellam
and Town1 through Town31. See `mind/filters.py` for the complete grammar.

## What changes when it learns

1. The lossless input filter encodes 208 atomic words plus raw UTF-8 bytes.
   A tied 464 by 32 dictionary projects them into the field. All three
   models get identical IDs. For tronMind only, sentence-final punctuation
   also triggers a contact derived from the words already received. For
   example, the two forms of a residence statement and question share
   a subject key. A statement supplies the position of the value.
2. Two Slate FieldPlanes each fire two of four sites with lateral
   transmission. A staggered one-step drive, private content registers
   and 20 trace lanes per layer persist across calls. Between planes a
   LogicStack selects hard symbols with a straight-through training
   derivative and settles four reciprocal planes for two even/odd sweeps.
3. The episodic layer adapts Round 9 MemoryColumns. A fixed multiplicative
   hash selects one of 64 tagged slots. Four eight-lane groups write
   a shared learned transform of the RMS-normalized lexical code plus a
   learned fraction of the normalized contextual readout. A write moves the
   previous vector to the drift register and replaces the tag and current
   vector. Silence preserves both exactly. A tag mismatch releases zero.
   The address projection supplies contact confidence. The root times the
   query competes with a positive sensitivity times absolute vector drift
   inside a sigmoid. A learned read transform, release and gain add the
   retrieved signal to the output field. No past-token similarity matrix,
   temporal softmax, literal tape or outer-product accumulation is used by
   tronMind. The only softmax in its prediction path is over output IDs.
4. A friend question decodes the first signal against unit-normalized
   dictionary rows. The winning internal ID addresses a residence contact.
   Two additional reciprocal sweeps condition its read. There is no supplied
   intermediate answer. This variable compute is grammar-triggered, not a
   learned confidence policy. Normalizing the internal decoder corrected a
   failure observed with the raw dot product on the example above.
5. The tied dictionary decodes a one-ID task answer or generates dialogue
   autoregressively. The fast bank holds 16 KiB of FP32 vectors plus
   64 tags. Trace and lag tensors add 320 bytes. For vectorized execution
   each composition takes a temporary snapshot of 64 tag/owner triples
   referencing earlier writes. Only the two vector generations and current
   tags survive a tile. There is no growing transcript in model state.

During meta-training a pack starts empty. Answer loss backpropagates
through same-pack reads into writes, gates, code and field. Hashing,
replacement, syntax, hard second-hop indexing and hop count are fixed.
Identity initialization of read/write is a strong prior. Pre-training
fact accuracy with active columns was already 54% and 62%. The ablations
show a benefit from training and a dependence on runtime writes. They
do not isolate the contribution of spatial coupling versus lexical copying.

## Mindbench protocol

Each seed supplies one paired continuous stream per model. Carry crosses
256-ID execution tiles, with a boundary adjustment for a pending write.
There are no resets between tasks, no gradients, optimizer steps or
teacher-forced replies. Questions are followed by newline. The scoring
table is separate and only consulted after prediction. Fact values occur
in the teaching sentences as intended. A parity split excludes test
name–town bindings from training. Test mappings use 24 held-out artists.
Each training pack mixes six direct answer losses, one dialogue, synthetic
input and a 64-character slice of the local Slate report before section 7.
The objective is mean answer NLL + 0.6 dialogue NLL + 0.4 (stream NLL +
Slate fixed auxiliaries where applicable). AdamW uses .004 and unit
gradient clipping. No learning rate sweep.

* Teach N residences, insert 0, 64 or 256 unrelated IDs, then query in
  reverse order. Gap is the added delay after the whole list. Actual
  age includes intervening facts and questions. Outside means the final
  teaching period is at least 32 IDs behind the question mark. Only six
  questions per seed fall inside. No conclusions about short-context
  parity follow from those six.
* Teach friendship and residence separately for 12 pairs. For rule learning
  each artist implements a random eight-color permutation. For example,
  teach “Artist0 paints red boats blue.” and ask “What color does Artist0
  paint red toys?” Test all colors after 0, 2, 4 and 8 examples per artist
  on changing objects. The filter supplies object invariance. This is
  transfer of a mapping to new combinations, with no evidence for
  extrapolation to unseen colors.
* Teach 16 more permutations. Score all eight outputs immediately per
  artist and again on new objects after all switches. Forgetting is the
  difference in percentage points. The oldest tasks suffer most from
  slot overwrites. JSON includes each task separately.
* Continue with 2,048 held-out characters following the section 7 marker
  of SLATE_REPORT.md. BPB divides total negative log2 likelihood by actual
  UTF-8 byte count. This is a small within-document split. Then greedily
  generate three familiar greetings. These samples check basic language
  output, with no claim of open-domain dialogue.

## CPU results

FP32, one thread. All scores except BPB are percentages. Rule averages all
four checkpoints including zero examples. New and old each have 128 probes.

| model | seed | facts | inside | outside | composition | rule | new | old | BPB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tronMind |101|76.67|100|76.19|100|43.75|100|50|4.304|
| tronMind |131|76.67|100|76.19|100|42.97|100|50|4.273|
| transformer |101|3.67|16.67|3.40|8.33|12.50|12.50|12.50|4.727|
| transformer |131|3.33|0|3.40|0|12.50|12.50|12.50|4.660|
| fixed |101|3.67|0|3.74|0|14.06|12.50|12.50|4.478|
| fixed |131|2.00|0|2.04|8.33|12.50|12.50|12.50|4.373|

| model / seed | N4 | N16 | N80 | gap 0 | gap 64 | gap 256 | 0 / 2 / 4 / 8 examples |
|---|---:|---:|---:|---:|---:|---:|---|
| tronMind 101 |91.67|95.83|72.08|77|77|76|0 / 25 / 50 / 100|
| tronMind 131 |100|91.67|72.50|78|77|75|0 / 25 / 48.44 / 98.44|
| transformer 101 |0|4.17|3.75|7|2|2|12.5 / 12.5 / 12.5 / 12.5|
| transformer 131 |8.33|0|3.75|4|3|3|12.5 / 12.5 / 12.5 / 12.5|
| fixed 101 |0|4.17|3.75|4|2|5|12.5 / 18.75 / 12.5 / 12.5|
| fixed 131 |0|0|2.50|1|3|2|12.5 / 12.5 / 12.5 / 12.5|

Each N pools 3N questions and each gap pools 100. The 80-fact blocks
recover about 58 answers on average from 64 slots. The hash and sequential
IDs affect occupancy. Long silent intervals cost little accuracy here.
Competing writes cost 50 points on continual retention. Both baselines
show little forgetting because they acquired little. The transformer
gets one layer with 32 IDs of context and fixed keeps its standard tiny
literal tape. Neither gets the structured contacts. The comparison
measures complete systems with different inductive biases and state sizes.
It cannot establish a general architecture or compute multiplier win.
Seed 131 also answered “Who are you?” with “I am well.”

## Arithmetic and verification

| model | parameters | training IDs 101 / 131 | steps per seed | estimated GFLOPs 101 / 131 |
|---|---:|---:|---:|---:|
| tronMind |21,594|108636 / 108618|500|15.999 / 15.997|
| transformer |21,984|104266 / 104259|480|15.988 / 15.987|
| fixed |21,745|112543 / 112526|518|15.993 / 15.991|

Whole packs stop before 16 GF per fit. `mind.run.cost` uses Slate packCost
(two FLOPs per MAC, approximately three forward passes for training).
Fixed costs 142,108 FLOPs/ID. Transformer training uses the same causal
32-ID mask as inference, tiled at one query per block, charging 32 pairs
per ID instead of a dense square, for 153,336 FLOPs/ID. For T inputs,
W writes, R reads including second hops and H second hops, tronMind
adds to the register backbone at width D=32 and vocabulary V=464

    6912 (T + H) + 3 [30 D W + 42 D R + 6 D V H]

including a conservative normalized internal decoding allowance. A
214-ID example costs 147,298 FLOPs/ID. Easy and composition query tokens
use 2 and 4 logic sweeps respectively. An extra hop adds one read,
one symbol decode and 2,304 forward logic FLOPs. Ledger estimates omit
integer indexing, parsing, snapshots, optimizer, evaluation and memory
traffic. Budget matching covers estimated training arithmetic only.

```bash
.venv/bin/python -m unittest discover -s tests -p 'test*.py'
.venv/bin/python -m unittest discover -s prototype -p 'test*.py'
bash -n runs/slate-v4/l4_round10.sh
```

107 tests ran with four skips and all seven prototype tests passed.
Checks include target substitution, prefix versus continued execution
across overwrites for all three models, frozen parameters, silent
retention, bounded bank shape and gradients reaching writes and planes.

On a prepared L4 run `runs/slate-v4/l4_round10.sh`. It uses the specified
venv and HF_HOME, local text, the same tiny architectures, 160 GF per
fit and eight benchmark repetitions per continuous stream. Six fits
total roughly 30,000 updates. Even at 0.4 s/update this leaves about
40 minutes of four hours for startup, evaluation and saves. This is a
planning estimate. Only shell syntax and the CPU path were verified.
Each arm/seed saves a JSON record and weights under runs/slate-v4/mind-l4.
