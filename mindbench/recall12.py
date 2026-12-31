"""Locate failures in exact chat recall and test sensitivity to the supplied name."""
import random
from statistics import mean, stdev
from time import monotonic

import torch

from mind.model import TronChat
from .data import fresh, memory


def consume(model, ids, state=None):
    for part in ids.split(model.cfg.context):
        logits, state = model(part, state)
    return logits[-1].float(), state


def forced(model, state, logits, targets):
    scores = []
    for i, target in enumerate(targets):
        if i:
            logits, state = consume(model, targets[i-1:i], state)
        scores.append(logits.log_softmax(-1))
    logp = torch.stack(scores)
    correct = logp.argmax(-1) == targets
    return correct, logp.gather(-1, targets[..., None]).squeeze(-1)


def swap_case(codec, rng):
    # Match fact lengths so a different absolute position cannot give away
    # the intervention. Same fact template, question, suffix and gold tokens.
    by_size = {}
    for _ in range(100):
        name = fresh(rng, True)
        fact = codec.encode(f'User: At birth I was named {name}.\n')
        if len(fact) in by_size:
            other, foil = by_size[len(fact)]
            if other != name:
                return [fact, foil], codec.reply(name)
        by_size[len(fact)] = (name, fact)
    raise RuntimeError('Unable to pair names')


def intervention(model, codec, seed, noise, device):
    facts, target = swap_case(codec, random.Random(seed))
    _, state = consume(model, torch.tensor(facts, device=device).T.contiguous())
    suffix = noise + codec.encode('\nWhich name did I give you?\nTron:')
    _, before = consume(model, torch.tensor([suffix[:-1]]*2, device=device).T.contiguous(), state)
    last = torch.full((1, 2), suffix[-1], device=device)
    logits, state = consume(model, last, before)
    gold = torch.tensor([target]*2, device=device).T.contiguous()
    hit, scores = forced(model, state, logits, gold)
    advantage = scores[:, 0]-scores[:, 1]
    result = dict(name_advantage_nats=advantage[:-1].sum().item())
    if not noise:
        # Preserve the exact name and target segmentation. Only the wording
        # switches from the held paraphrase to two training templates.
        name = codec.decode(target[:-1]).strip()
        seen = codec.encode(f'User: My name is {name}.\n') + codec.encode("\nWhat's my name?\nTron:")
        seen_logits, seen_state = consume(model, torch.tensor(seen, device=device)[:, None])
        seen_hit, seen_scores = forced(model, seen_state, seen_logits, gold[:, :1])
        result.update(paraphrase_exact=int(hit[:, 0].all()), familiar_exact=int(seen_hit.all()),
                      familiar_gain_nats=(seen_scores[:-1, 0]-scores[:-1, 0]).sum().item())
    if isinstance(model, TronChat):
        # Swap only the plastic state immediately before the final question token.
        planes, columns = before
        rate, bank = columns
        result['bank_difference_rms'] = (bank[0]-bank[1]).square().mean().sqrt().item()
        altered = (planes, (rate.flip(0), bank.flip(0)))
        swapped, tail = consume(model, last, altered)
        _, foil = forced(model, tail, swapped, gold)
        result['column_swap_cost_nats'] = (scores[:-1, 0]-foil[:-1, 0]).sum().item()
    return result


@torch.inference_mode()
def run(ctx):
    tron, control, codec = ctx.pair('chat')
    trials = 2 if ctx.toy else 32
    gaps = (0, 40) if ctx.toy else (0, 64, 576, 1088)
    rng = random.Random(11)
    # Independent distractors, including competing names.
    noise = codec.encode(' '.join(f'{fresh(rng, True)} lives in {fresh(rng, True)}.'
                                  for _ in range(320)))
    start = last = monotonic()
    rows, records = [], {}
    for g, gap in enumerate(gaps):
        records[gap] = {}
        for arm, model in enumerate((tron, control)):
            cases = []
            for i in range(trials):
                seed = 30000+i
                prompt, target = memory(codec, random.Random(seed), noise, gap, held=True)
                logits, state = consume(model, torch.tensor(prompt, device=ctx.device)[:, None])
                correct, scores = forced(model, state, logits,
                                         torch.tensor(target, device=ctx.device)[:, None])
                hit = correct.flatten().tolist()
                # Byte BPE may merge a leading space with the first letters.
                initial = int(codec.decode(target[:1]).isspace())
                cases.append(dict(seed=seed, initial_letter=int(hit[initial]),
                                  spelling=int(all(hit[:-1])), answer_tokens=len(hit)-1,
                                  first_error=next((j for j, ok in enumerate(hit) if not ok), None),
                                  exact=int(all(hit)), first=int(hit[0]),
                                  content=mean(hit[:-1]), terminator=int(hit[-1]),
                                  content_nll=-scores[:-1].mean().item(),
                                  **intervention(model, codec, seed, noise[i:i+gap], ctx.device)))
                if monotonic()-last > 25 or i+1 == trials:
                    ctx.progress('chat recall', (2*g+arm)*trials+i+1, 2*len(gaps)*trials, start)
                    last = monotonic()
            records[gap][('tron', 'transformer')[arm]] = cases
        for metric, unit in [('exact', 'accuracy'), ('content', 'token accuracy'),
                             ('name_advantage_nats', 'nats')]:
            values = [[case[metric] for case in cases] for cases in records[gap].values()]
            se = stdev(a-b for a, b in zip(*values))/trials**.5
            desc = ('true vs swapped fact, separate name task' if unit == 'nats' else
                    'through end marker' if metric == 'exact' else 'gold prefix, excludes end')
            rows.append(dict(probe=f'chat {metric} gap {gap} ({unit})', higher=True,
                             tron=mean(values[0]), transformer=mean(values[1]),
                             notes=f'{desc}, n={trials}, paired SE {se:.3g}'))
        ctx.emit('recall', rows, records)
