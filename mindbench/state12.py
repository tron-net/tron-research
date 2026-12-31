"""Counterfactual streams for the trained event and association models."""
from statistics import mean, pstdev
from time import monotonic

import numpy as np
import torch

from mind.model import Transformer
from .algorithm12 import models, examples


def twins(task, length, pairs, seed, revise=False):
    """Give matched lanes conflicting histories, then exactly the same observations."""
    rng = np.random.default_rng([seed, length, 905])
    x, y = examples(task, length, pairs, rng)
    if task in ('latch', 'noisy_latch'):
        x[1:] = 2 if task == 'latch' else torch.from_numpy(rng.integers(2, 32, (length-1, pairs)))
        y[-1] = x[0]
        change = 0
        classes = 2
    else:
        change = 2*(x[:8:2] == x[-1]).long().argmax(0)+1
        classes = 8
    other = x.clone()
    label = (y[-1]+1) % classes
    other[change, torch.arange(pairs)] = label
    if revise:
        # Same queried key, new value. Both updates precede the session break.
        x[12], other[12] = x[-1], other[-1]
        x[13], other[13] = label, y[-1]
        label, original = y[-1], label
    else:
        original = y[-1]
    return torch.cat((x, other), 1), torch.cat((original, label))


@torch.inference_mode()
def evaluate(model, x, gold):
    # A lane represents one isolated session. Resume once with the other
    # user's history by scoring the identical suffix against exchanged labels.
    state = model(x[:16])[1]
    def resume(state):
        for chunk in x[16:].split(model.cfg.context):
            logits, state = model(chunk, state)
        if not logits[-1].isfinite().all():
            raise FloatingPointError('Invalid session scores')
        return logits[-1].argmax(-1)

    def score(pred):
        return (pred == gold).float().mean().item()

    pred = resume(state)
    half = len(gold)//2
    result = dict(correct=score(pred), swapped=score(pred.roll(half)),
                  reset=score(resume(None)),
                  both=(pred == gold).view(2, half).all(0).float().mean().item())
    if isinstance(state, tuple):
        planes, memory = state
        no_register = [(lag, torch.zeros_like(register)) for lag, register in planes]
        no_lag = [(torch.zeros_like(lag), register) for lag, register in planes]
        result.update(clear_registers=score(resume((no_register, memory))),
                      clear_lags=score(resume((no_lag, memory))),
                      clear_columns=score(resume((planes, None))),
                      clear_planes=score(resume(([None]*len(planes), memory))))
    return result


@torch.inference_mode()
def retention(model):
    """Probe both possible initial events once, across a geometric delay sweep."""
    x, gold = twins('latch', 65536, 1, 11)
    device = model.embedding.weight.device
    x, gold = x.to(device), gold.to(device)
    result = {}
    state = None
    pos = 0
    for stop in (64, 128, 256, 512, 1024, 4096, 16384, 65536):
        if isinstance(model, Transformer):
            scores = model(x[stop-model.cfg.context:stop])[0]
        else:
            for block in x[pos:stop].split(512):
                scores, state = model(block, state)
        pos = stop
        if not scores[-1].isfinite().all():
            raise FloatingPointError('Nonfinite quiet stream')
        result[stop] = (scores[-1].argmax(-1) == gold).float().mean().item()
    return result


def run(ctx):
    seeds = [11] if ctx.toy else [11, 29]
    start = monotonic()
    rows, details = [], {}
    for index, (task, label, revise) in enumerate([
            ('latch', 'quiet sensor', False), ('noisy_latch', 'busy sensor', False),
            ('recall', 'private binding', False),
            ('recall', 'corrected binding', True)]):
        # Quiet streams have exactly two possible histories at each length.
        pairs = 1 if task == 'latch' else 2 if ctx.toy else 64
        for length in (64, 1024):
            key = f'{label} {length}'
            runs = details[key] = []
            for seed in seeds:
                x, gold = (v.to(ctx.device) for v in twins(task, length, pairs, seed, revise))
                arms = models(ctx.toy, seed, task == 'recall')
                result = dict(seed=seed, pairs=pairs)
                sweep = task == 'latch' and length == 1024 and not ctx.toy
                if sweep:
                    result['retention'] = {}
                for name, model in arms.items():
                    path = ctx.out/f'algorithm-{task}-{seed}-{name}.pt'
                    bundle = torch.load(path, weights_only=True, map_location='cpu')
                    model.load_state_dict(bundle['weights'])
                    result[name] = evaluate(model.eval().to(ctx.device), x, gold)
                    if sweep:
                        result['retention'][name] = retention(model)
                runs.append(result)
            if sweep:
                for stop in runs[0]['retention']['tron']:
                    a, b = ([r['retention'][k][stop] for r in runs] for k in ('tron', 'transformer'))
                    rows.append(dict(probe=f'hold switch {stop} accuracy', higher=True,
                                     tron=mean(a), transformer=mean(b),
                                     notes=f'two possible inputs, SD {pstdev(a):.3f}/{pstdev(b):.3f}'))
            for metric in ('correct', 'both'):
                a, b = ([r[k][metric] for r in runs] for k in ('tron', 'transformer'))
                note = f'{pairs} pairs/seed, seed SD {pstdev(a):.3f}/{pstdev(b):.3f}'
                if task == 'recall':
                    note += f", modified Hebbian {mean(r['hebbian'][metric] for r in runs):.3f}"
                rows.append(dict(probe=f'{key} {metric} accuracy', higher=True,
                                 tron=mean(a), transformer=mean(b), notes=note))
            ctx.emit('sessions', rows, details)
            ctx.progress('session contrasts', 2*index+1+(length > 64), 8, start)
