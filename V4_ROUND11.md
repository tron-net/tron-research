# Round 11 — TronChat

## Status

This is an implementation and CPU verification pass. There is no trained Round 11
checkpoint or measured language result yet. The L4 run is deliberately separate.
Round 10's parser and reply lookup invalidated its language comparison. Discard
the 76.7% versus 3.5% result.

## Run and talk

From the repository root on the prepared L4, run

```bash
runs/slate-v4/l4_round11.sh
```

TronChat finishes first. When the log prints `TronChat ready`, you can chat
in another terminal while the comparison continues. Use CPU during the
baseline to leave the L4 available for training.

```bash
/data/slate-work/.venv/bin/python -m mind.chat \
  --device cpu --ckpt /data/slate-work/runs/slate-v4/tronchat-r11/chat.pt
```

Omit `--device cpu` for automatic GPU selection. Use `transformer.pt` to talk to the control. The CLI
identifies the architecture from the checkpoint. For CPU use, copy either
file and run `python -m mind.chat --device cpu --ckpt chat.pt`.
Use a Python environment with PyTorch and, for a BPE checkpoint, Hugging Face
`tokenizers`. The vocabulary and merges are inside the checkpoint. No model
hub access is needed for chat. The default sampler uses top 40, temperature
0.65 and at most 96 new tokens. Set `--temperature 0` for greedy decoding.
EOF or Ctrl-C ends the conversation. Starting a new process clears all personal
state. There is no online optimizer or persistent user database.

## What learns

* Only token IDs reach the network. The L4 run requires Hugging Face `tokenizers` at
  preflight. It decodes the first 1,500 web training documents as UTF-8
  before fitting a shared byte-level BPE with up to 8,192 entries plus an
  end marker. Raw bytes remain available for tests and legacy checkpoints.
* Eight 512-wide planes batch independent streams along the lane dimension.
  Each projects current activity and a learned one-tick delay into 1,024
  channels. Eight of 16 sites fire and diffuse through the Slate grid. Each
  channel maintains a private gated register. The previous register trace,
  field and direct input drive a gated residual followed by a token-local
  feed-forward block. Slate's Triton kernels handle transmission, clocks,
  trace scans and gated reads when available. The same causal operations have
  PyTorch fallbacks. Training uses bf16 projections, fp32 recurrent state and
  fused AdamW on the L4.
* Midway, a variant of Slate MemoryColumns uses the learned address bits as
  32 independent firing decisions, each controlling 16 values. A recent
  candidate spike average raises each contact's firing threshold. A hard
  spike overwrites that column with a learned contextual payload. Silence
  preserves it exactly. Learned read gates combine current activity and
  disagreement with stored contents. Gradients use a sigmoid surrogate for
  firing. The parallel scan composes local keep/overwrite operations. There
  is no key-query product, history attention, token cache or retrieval index
  in TronChat.
* The four reciprocal LogicStack planes settle for two sweeps. A learned halt
  decision selects another two per token. During training and batched prefill
  both paths are computed and gated. Single-token inference skips the extra
  work when halted. A tied vocabulary projection predicts the next token.
* Conversation state carries across every chunk and user turn. The training
  gradient spans 512 tokens, with independent starts for each batch lane.
  A stored value can live arbitrarily long **if no later spike overwrites it**.
  Capacity is finite. No test here proves the model learned when to preserve
  a fact. The CPU retention test forces silence to check the mechanism.

## Data, budget and comparison

The script installs nothing. It checks the prepared environment, uses the
requested HF cache paths and streams FineWeb-Edu sample-10BT through Slate.
The first 32 documents are reserved before tokenizer fitting and exact document
duplicates excluded from the web training stream. The second stage uses
HuggingFaceTB/smol-smoltalk with smoltalk as a fallback. It trains only on
assistant continuations including the end marker. User turns and padding are
masked. Synthetic examples draw new random names and places with disjoint
training and evaluation checksums. They mix in real web text or insert a
fact before a chat exchange and ask in a later turn. Evaluation wording lives
in the data generator. No question type, span, target or write location enters
the model.

The first 256 chat conversations are held out. Training skips any later
conversation containing an exact held-out prompt and reply pair. The chat test
uses unique complete replies fitting in 512 prediction positions, evaluated
as separate turns. `held_chat.loss` is mean natural-log loss per reply token.
`held_chat.bpb` divides the same total loss by ln(2) and the number of UTF-8
reply bytes. Both score the leading separator space and exclude prompts,
padding and the artificial end marker. Long replies that do not fit are
excluded, so these scores describe shorter exchanges.

### Paired budget

With 8,193 vocabulary rows and 512-token sequences the planned sizes are

| Model | Parameters | Estimated training FLOPs per token |
| --- | ---: | ---: |
| TronChat | 36,001,961 | 217,896,960 |
| Transformer | 36,235,776 | 228,092,928 |

The transformer has eight layers, eight heads, width 512 and feed-forward
width 2,816. The runner checks the parameter difference is within 10% for
the actual vocabulary. The FLOP estimate counts six operations per matrix
multiply-accumulate for forward and both gradients. It includes the tied
vocabulary projection, both training-time settling passes, repeated column
projections and triangular query-key and attention-value products. It omits
pointwise operations, scans, sparse routing, optimizer work and implementation
overhead. These are analytical matrix-operation estimates. The L4's actual
throughput and peak memory are unmeasured.

After data and tokenizer setup, Step-0 runs the first 24 real web batches
through both models on the GPU with finite-gradient checks. The transformer
then pauses with its optimizer state intact. TronChat finishes pretraining
and reply-only fine-tuning with memory examples mixed in. The runner saves
`chat.pt` immediately, completes the evaluations and writes the 20 raw
dialogues to `tron_samples.txt` and the results to `tron_metrics.json`.
This partial file has `tron_complete` true and `complete` false.

Only then does the transformer resume at web batch 25, followed by the full
chat stream. Temporary files retain both stages' 8 × 512 inputs and masked
labels at eight bytes per input position until replay finishes. The log
includes cumulative tokens/s and stage ETA at step one, after smoke and
every 30 seconds.

Both stages target half the available training time per model. The script
measures each update from input transfer through synchronized optimizer
completion, excluding shared data preparation, file I/O and evaluation. The
faster transformer uses additional passes over the recorded pairs in order
until its training seconds, processed tokens and estimated FLOPs each reach
TronChat's totals **in each stage**. No new examples are introduced during
replay. The learning rate decays with each model's own active time. Extra
exposures can affect generalization. This is a comparison under a training
budget, with exact data overlap and potentially different epoch counts.

After setup, the time remaining until 12,900 seconds from process start
is divided equally. TronChat uses about 76% of its half for web training
and 24% for tuning. With quick setup, expect the checkpoint around 1 h 48 min
from launch. The run reserves 1,080 seconds for evaluation and overhead,
with a 13,650-second deadline for matching the training budgets. The shell limits preflight to 60 seconds and the run including
evaluation to 13,980 seconds. Together with kill grace periods the cap is
3 h 54 min 20 s. Slow downloads reduce training time. A timeout can leave
partial results. Inference checkpoints are replaced atomically every five
minutes and at stage boundaries. They omit optimizer resume state.

## Reading the outputs

Use `metrics.json` only when both `complete` and `budget_matched` are true.
Each model reports `parameters`, `flops_per_token`, `training_flops`,
`wall_seconds`, `tokens` (processed positions including padding), `targets`
(unmasked predictions), `held_web`, `held_chat` and `exact_by_gap`. The nested
`web` and `chat` records include steps, replay steps, time, tokens, FLOPs,
last training loss and stage-end web scores. Top-level `elapsed` includes
setup, both models and evaluation. A budget failure aborts the comparison.

The run directory keeps `web.pt`, `transformer-web.pt`, `chat.pt` and
`transformer.pt`. `side_by_side.txt` is tab-separated with one row per user
turn and paired output columns for the same 20 dialogues. Standard CSV quoting
preserves embedded tabs, quotes and newlines. Each model keeps its own history
and starts each turn with the same sampling seed. The TronChat column
reuses the exact replies from `tron_samples.txt`. Both files include failures,
with malformed raw bytes escaped for display.

Web BPB divides summed held-out next-token negative log likelihood by ln(2)
and the UTF-8 byte count. It scores up to 8,192 bytes per held document with
common 512-token resets and an unscored start marker. Recall uses 32 cases
per gap of 0, 64, 576 or 1,088 distractor tokens. A hit requires every greedy
token through the end marker to match. Scoring along the gold prefix gives
the same exact-match decision as free greedy decoding. The control keeps its
last 512 tokens.

Expect a small experimental language model. Short continuations and familiar
chat patterns are plausible. Repetition, invented facts, missed names and
poor reasoning are serious risks. Human-like thinking and useful long-gap
recall remain unproven. The CPU smoke uses generated fixture data and checks
the whole path through saving, reloading and generation. Its scores say
nothing about conversational quality.

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python -m unittest discover -s prototype
```
