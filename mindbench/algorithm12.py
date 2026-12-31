"""Fresh random streams, full-vocabulary supervision and final-state accuracy."""
from statistics import mean, pstdev
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mind.model import Config, Transformer, TronChat, advance, previous, rms
from .run import flops_per_token

TASKS = ('latch', 'recall', 'noisy_latch', 'copy', 'dyck', 'parity', 'count', 'mod5')
LENGTHS = (64, 256, 1024)


def examples(task, n, batch, rng):
    shape = n, batch
    lanes = np.arange(batch)
    if task in ('latch', 'noisy_latch'):
        # A set/reset event once every 32 ticks in expectation.
        x = rng.integers(64, size=shape).clip(max=2)
        x[0] = rng.integers(2, size=batch)
        last = np.maximum.accumulate((x != 2)*np.arange(n)[:, None], axis=0)
        y = x[last, lanes]
        if task == 'noisy_latch':
            # Non-events now vary, so a constant-input fixed point is insufficient.
            x = np.where(x == 2, rng.integers(2, 32, size=shape), x)
    elif task == 'dyck':
        # Prefixes of Dyck-2, depth <=8. Predict the popped type at a
        # generic close. Force a final pop (odd prefix has positive depth).
        x = rng.integers(2, size=shape)
        y = np.full(shape, -100)
        depth = np.zeros(batch, dtype=int)
        stack = np.zeros((9, batch), dtype=int)
        coins = rng.integers(2, size=shape)
        for i in range(n):
            pop = ((coins[i] == 1) | (depth == 8) | (i == n-1)) & (depth > 0)
            y[i, pop] = stack[depth[pop], lanes[pop]]
            x[i, pop] = 2
            depth += 1 - 2*pop
            stack[depth[~pop], lanes[~pop]] = x[i, ~pop]
    elif task in ('recall', 'copy'):
        # Identical random distractor distribution at each length.
        x = rng.integers(16, 32, size=shape)
        y = np.full(shape, -100)
        if task == 'copy':
            x[0] = y[-1] = rng.integers(8, size=batch)
            x[-1] = 12
        else:
            keys = rng.random((4, batch)).argsort(axis=0)+8
            x[:8:2] = keys
            x[1:8:2] = rng.integers(8, size=(4, batch))
            query = rng.integers(4, size=batch)
            x[-1] = keys[query, lanes]
            y[-1] = x[2*query+1, lanes]
    elif task in ('count', 'parity', 'mod5'):
        x = rng.integers(5 if task == 'mod5' else 2, size=shape)
        if task == 'count':
            y = ((2*x-1).cumsum(0) > 0).astype(int)
        else:
            y = x.cumsum(0) % (5 if task == 'mod5' else 2)
    else:
        raise ValueError(task)
    return torch.from_numpy(x), torch.from_numpy(y)


class Hebbian(nn.Module):
    """Experimental column replacement. Learned gated successor associations."""
    def __init__(self, width):
        super().__init__()
        d = width//4
        self.key = nn.Linear(d, d//2, bias=False)
        self.value = nn.Linear(d, d//2, bias=False)
        self.write = nn.Linear(d, 1)
        self.read = nn.Linear(d//2, d, bias=False)

    def forward(self, x, state):
        u = rms(x).view(*x.shape[:2], 4, -1)
        k = F.normalize(self.key(u), dim=-1)
        v = self.value(u)*self.write(u).sigmoid()
        d = k.size(-1)
        lag, bank = state if state is not None else (
            torch.zeros_like(k[0]), k.new_zeros(*k.shape[1:], d))
        add = previous(lag, k).unsqueeze(-1)*v.unsqueeze(-2)
        saved = advance(torch.ones_like(add), add, bank)
        retrieve = (k.unsqueeze(-1)*previous(bank, saved)).sum(-2)
        return x+self.read(retrieve).flatten(2), (k[-1].detach().clone(), saved[-1].detach().clone())


class HebbianTron(TronChat):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.columns = Hebbian(cfg.width)


def models(toy, seed, variant):
    width = 32 if toy else 64
    dims = dict(width=width, vocab=32, context=64, layers=2)
    torch.manual_seed(seed)
    tron = TronChat(Config(**dims))
    torch.manual_seed(seed)
    control = Transformer(Config(**dims, inner=160 if toy else 336))
    pair = dict(tron=tron, transformer=control)
    if variant:
        torch.manual_seed(seed)
        pair['hebbian'] = HebbianTron(Config(**dims))
    return pair


@torch.inference_mode()
def accuracy(model, x, y):
    model.eval()
    # Only the final prediction is scored. The last window is therefore exact.
    if isinstance(model, Transformer):
        x = x[-model.cfg.context:]
    state = None
    for part in x.split(model.cfg.context):
        scores, state = model(part, state)
    if not scores[-1].isfinite().all():
        raise FloatingPointError('nonfinite synthetic evaluation')
    return (scores[-1].argmax(-1) == y[-1]).float().mean().item()


def train(ctx, task, seed, steps, batch):
    arms = models(ctx.toy, seed, task == 'recall')
    costs = ctx.match(arms['tron'], arms['transformer'], 64)
    if 'hebbian' in arms:
        alt = arms['hebbian']
        # r11 accounting covers projections. Additionally charge the outer
        # product and matrix read for all four heads (six FLOPs per MAC).
        flops = flops_per_token(alt)+6*2*4*(alt.cfg.width//8)**2
        if abs(flops/flops_per_token(arms['transformer'])-1) > .05:
            raise ValueError('Hebbian compute mismatch')
        costs = dict(base=costs, variant=ctx.match(alt, arms['transformer'], 64),
                     hebbian_adjusted_flops=flops)
    rng = np.random.default_rng(seed)
    opts = {k: torch.optim.AdamW(m.to(ctx.device).parameters(), lr=.003,
                                 fused=ctx.device == 'cuda') for k, m in arms.items()}
    label = f'algorithm-{task}-{seed}'
    start = saved = logged = monotonic()
    for step in range(1, steps+1):
        x, y = (t.to(ctx.device) for t in examples(task, 64, batch, rng))
        for name, model in arms.items():
            opt = opts[name]
            opt.zero_grad(set_to_none=True)
            scores = model(x)[0]
            loss = F.cross_entropy(scores.flatten(0, 1), y.flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        if monotonic()-saved >= 290 or step == steps:
            for name, model in arms.items():
                ctx.save(f'{label}-{name}', model, step)
            saved = monotonic()
        if step in (5, steps) or monotonic()-logged > 30:
            ctx.progress(label, step, steps, start)
            logged = monotonic()
    results = {}
    for length in LENGTHS:
        rng = np.random.default_rng([seed, length, 7301])
        batches = 1 if ctx.toy else 8
        scores = {name: [] for name in arms}
        for _ in range(batches):
            x, y = (t.to(ctx.device) for t in examples(task, length, batch, rng))
            for name, model in arms.items():
                scores[name].append(accuracy(model, x, y))
        results[length] = {k: mean(v) for k, v in scores.items()}
    return dict(costs=costs, accuracy=results, seed=seed, trials_per_length=batch*batches)


def run(ctx):
    steps, batch, seeds = (2, 2, [11]) if ctx.toy else (600, 64, [11, 29])
    start = monotonic()
    rows, records = [], {}
    for i, task in enumerate(TASKS):
        runs = records[task] = []
        for seed in seeds:
            runs.append(train(ctx, task, seed, steps, batch))
            ctx.emit('algorithm', rows, dict(steps=steps, batch=batch, records=records))
        for length in LENGTHS:
            data = [r['accuracy'][length] for r in runs]
            a, b = ([r[k] for r in data] for k in ('tron', 'transformer'))
            note = f'final tick, train 64, seed SD {pstdev(a):.3f}/{pstdev(b):.3f}'
            if task == 'recall':
                alt = [r['hebbian'] for r in data]
                note += f', modified Tron (Hebbian) {mean(alt):.3f} ± {pstdev(alt):.3f}'
            rows.append(dict(probe=f'{task} {length} accuracy', higher=True,
                             tron=mean(a), transformer=mean(b), notes=note))
        ctx.emit('algorithm', rows, dict(steps=steps, batch=batch, records=records))
        ctx.progress('algorithm tasks', i+1, len(TASKS), start)
