"""TronChat first, then a budget-matched control on recorded training batches."""
import argparse
import hashlib
import json
import math
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import chain, count
from pathlib import Path

import torch
from torch.nn import functional as F

from mind.filters import Codec
from mind.model import Config, Transformer, TronChat
from .evaluate import bpb, recall, reply_metrics, transcripts, read_samples, write_samples, write_paired
from .streams import prepare, web_batches, chat_batches, sources, split_chat


def prefetch(batches, pool):
    pending = pool.submit(next, batches, None)
    while (pair := pending.result()) is not None:
        pending = pool.submit(next, batches, None)
        yield pair


def replay(file, length, batch, skip=0):
    size = 2*length*batch*4
    file.seek(skip*size)
    while buffer := file.read(size):
        yield torch.frombuffer(bytearray(buffer), dtype=torch.int32).view(2, length, batch).unbind()


def save(model, codec, path):
    temp = path.with_suffix('.tmp')
    torch.save(dict(config=asdict(model.cfg), weights=model.state_dict(),
                    transformer=isinstance(model, Transformer),
                    codec=codec.spec), temp)
    temp.replace(path)


def flops_per_token(model):
    """Training matmul FLOPs, including shared projections and causal attention."""
    from mind.fast import FastTron
    if isinstance(model, FastTron):
        return model.flops(1536)
    c = model.cfg
    d = c.width
    macs = d*c.vocab + d*d  # tied vocabulary projection and output transform
    if isinstance(model, Transformer):
        inner = model.blocks[0].linear1.out_features
        # QKV, output, FFN, and two triangular products per attention head.
        macs += c.layers*(4*d*d + 2*d*inner + (c.context+1)*d)
    else:
        def matrices(module):
            return sum(m.weight.numel() for m in module.modules()
                       if isinstance(m, torch.nn.Linear))
        macs += matrices(model.planes) + matrices(model.halt)
        # Four groups each. Training always computes both logic passes.
        macs += 4*matrices(model.columns) + 8*matrices(model.logic)
    return 6*macs  # multiply + add, forward + two backward products


class Learner:
    def __init__(self, model, name):
        self.model = model
        self.name = name
        self.device = model.embedding.weight.device
        self.opt = torch.optim.AdamW(model.parameters(), betas=(.9, .95), weight_decay=.05,
                                     fused=self.device.type == 'cuda')
        self.metrics = dict(parameters=sum(p.numel() for p in model.parameters()),
                            flops_per_token=flops_per_token(model),
                            training_flops=0, wall_seconds=0., tokens=0, targets=0)

    def begin(self, stage):
        self.model.train()
        self.stage = stage
        self.stats = self.metrics[stage] = dict(steps=0, replay_steps=0, tokens=0, targets=0,
                                                training_flops=0, wall_seconds=0.)

    def update(self, pair, progress, repeated=False):
        stats = self.stats
        start = time.monotonic()
        x, y = (v.to(self.device, dtype=torch.long, non_blocking=True) for v in pair)
        base = .0006 if self.stage == 'web' else .00015
        warmup = min(1., (stats['steps']+1)/100)
        for group in self.opt.param_groups:
            group['lr'] = base*warmup*(.6+.4*math.cos(math.pi*min(1., progress)))
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            logits, _ = self.model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.opt.step()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        seconds = time.monotonic()-start
        stats['last_loss'] = loss.item()
        stats['steps'] += 1
        stats['replay_steps'] += int(repeated)
        targets = int((pair[1] != -100).sum())
        for record in (stats, self.metrics):
            record['wall_seconds'] += seconds
            record['tokens'] += x.numel()
            record['targets'] += targets
            record['training_flops'] += x.numel()*self.metrics['flops_per_token']

    def log(self, deadline):
        s = self.stats
        speed = s['tokens']/s['wall_seconds']
        print(f"{self.name} {self.stage} step={s['steps']} replay={s['replay_steps']} "
              f"loss={s['last_loss']:.4f} {speed:.0f} tokens/s "
              f"stage ETA={max(0, deadline-time.monotonic()):.0f}s", flush=True)


def record_pair(tape, pair, digest):
    data = torch.stack(pair).numpy().tobytes()
    tape.write(data)
    digest.update(data)


def rebuild(tape, batches, target):
    digest = hashlib.sha256()
    targets = 0
    for step in range(1, target['steps']+1):
        pair = next(batches)
        record_pair(tape, pair, digest)
        targets += int((pair[1] != -100).sum())
        if step == target.get('prefix_batches') and digest.hexdigest() != target['prefix_sha256']:
            raise ValueError('Regenerated tape prefix differs from TronChat')
    if targets != target['targets']:
        raise ValueError('Regenerated target count differs from TronChat')
    if 'tape_sha256' not in target:
        print('Legacy tape has no full hash. Stream identity depends on unchanged sources.')
    elif digest.hexdigest() != target['tape_sha256']:
        raise ValueError('Regenerated tape differs from TronChat')


def matched(tron, control, match='time'):
    if match == 'flops':
        return control['tokens'] == tron['tokens'] and control['training_flops'] >= tron['training_flops']

    return all(control[key] >= tron[key] for key in ('training_flops', 'wall_seconds', 'tokens'))


def train_stage(learners, stage, batches, tape, deadline, snapshot, max_pairs=None,
                smoke_steps=0):
    """Record TronChat's entire stream. Only Step-0 also advances the control."""
    tron, control = learners
    tron.begin(stage)
    digest = hashlib.sha256()
    if smoke_steps:
        control.begin(stage)
        print(f'Step-0: first {smoke_steps} paired training steps on {tron.device}')
    if tron.device.type == 'cuda':
        torch.cuda.synchronize(tron.device)
    start = last_log = last_save = time.monotonic()
    budget = max(.01, deadline-start)
    while time.monotonic() < deadline and (max_pairs is None or tron.stats['steps'] < max_pairs):
        pair = next(batches)
        record_pair(tape, pair, digest)
        tron.update(pair, tron.stats['wall_seconds']/budget)
        count = tron.stats['steps']
        if count <= 16:
            tron.stats.update(prefix_batches=count, prefix_sha256=digest.hexdigest())
        if count <= smoke_steps:
            control.update(pair, control.stats['wall_seconds']/budget)
        now = time.monotonic()
        if count in (1, smoke_steps) or now-last_log >= 30:
            tron.log(deadline)
            if count <= smoke_steps:
                control.log(deadline)
            last_log = now
        if count == smoke_steps:
            print('Step-0 passed. Pausing transformer until TronChat evaluation is complete.')
        if now-last_save >= 300:
            snapshot()
            last_save = now
    if tron.stats['steps'] < max(1, smoke_steps):
        raise RuntimeError(f'Insufficient time for TronChat {stage} training')
    tron.stats['tape_sha256'] = digest.hexdigest()
    tron.log(deadline)
    snapshot()


def train_control(control, stage, target, tape, shape, deadline, snapshot, match='time'):
    """Continue after smoke without duplicating its prefix on the first pass."""
    if stage != 'web' or 'web' not in control.metrics:
        control.begin(stage)
    if control.device.type == 'cuda':
        torch.cuda.synchronize(control.device)
    skip = control.stats['steps']
    last_log = last_save = time.monotonic()
    budget = target['wall_seconds']
    eta = min(deadline, last_log + max(0., budget-control.stats['wall_seconds']))
    # Each record holds int32 inputs and masked labels.
    if tape.seek(0, 2) != 8*target['tokens'] or math.prod(shape)*target['steps'] != target['tokens']:
        raise RuntimeError(f'Incomplete {stage} replay data')
    while not matched(target, control.stats, match):
        for pair in replay(tape, *shape, skip=skip):
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Control {stage} budget unmet. No valid comparison.')
            repeated = control.stats['steps'] >= target['steps']
            progress = (control.stats['tokens']/target['tokens'] if match == 'flops'
                        else control.stats['wall_seconds']/budget)
            control.update(pair, progress, repeated=repeated)
            now = time.monotonic()
            if control.stats['steps'] == skip+1 or now-last_log >= 30:
                control.log(eta)
                last_log = now
            if now-last_save >= 300:
                snapshot()
                last_save = now
            if matched(target, control.stats, match):
                break
        if match == 'flops':
            if not matched(target, control.stats, match):
                raise RuntimeError('Single pass failed to match token and FLOP budget')
            break
        skip = 0
    control.log(eta)
    snapshot()


def write_metrics(path, metrics):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(metrics, indent=2)+'\n')
    temp.replace(path)
    print(json.dumps(metrics))


def run(out, web, chat, toy=False, smoke_steps=24, *, toy_bpe=False,
        match='time', control_only=False):
    start = time.monotonic()
    tag = 'eqflops' if match == 'flops' else ('time' if control_only else '')
    suffix = '-'+tag if tag else ''
    report = '_'+tag if tag else ''
    checkpoints = [out/f'transformer-web{suffix}.pt', out/f'transformer{suffix}.pt']
    paired_path = out/f'side_by_side{report}.txt'
    metrics_path = out/f'metrics{report}.json'
    if tag:
        outputs = [*checkpoints, paired_path, metrics_path]
        if not control_only:
            outputs.extend(out/name for name in ('web.pt', 'chat.pt', 'tron_samples.txt', 'tron_metrics.json'))
        for path in outputs:
            if path.exists():
                raise FileExistsError(path)

    seed, batch, codec = 11, 2 if toy else 8, None
    if control_only:
        metrics = json.loads((out/'tron_metrics.json').read_text())
        if not metrics['tron_complete'] or metrics['toy'] != toy:
            raise ValueError('Need a completed TronChat run with matching --toy setting')
        seed, batch = metrics['seed'], metrics['batch']
        cfg = Config(**metrics['config'])
        codec = Codec(torch.load(out/'chat.pt', map_location='cpu', weights_only=True)['codec'])
        if codec.end+1 != cfg.vocab:
            raise ValueError('Checkpoint tokenizer does not match recorded vocabulary')
        tron_rows = read_samples(out/'tron_samples.txt')
        tron_metrics = metrics['tronChat']
        metrics['tron_elapsed'] = metrics['elapsed']
    else:
        out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    codec, held, sample, docs = prepare(web, toy, bpe=toy_bpe, codec=codec)
    device = 'cpu' if toy else 'cuda'
    if not control_only:
        cfg = Config(vocab=codec.end+1, **(dict(width=32, layers=2, context=128)
                                           if toy else dict(inner=2816)))
    length = cfg.context
    held_chat, chat = split_chat(codec, iter(chat), length, 1 if toy else 256)
    if control_only:
        # Legacy runs lack hashes. Catch changed source splits before training.
        if (sum(size for _, _, size in held_chat) != tron_metrics['held_chat']['bytes']
                or len(held_chat) != tron_metrics['held_chat']['replies']
                or sum(len(reply) for _, reply, _ in held_chat) != tron_metrics['held_chat']['tokens']):
            raise ValueError('Held-out chat split differs from TronChat')
    noise = codec.encode('\n'.join(d.decode() for d in sample[:32]))
    test_noise = codec.encode('\n'.join(d.decode() for d in held))

    def long_enough(tokens):
        return tokens * (1+(length*3+128)//len(tokens))

    web_data = web_batches(codec, docs, length, batch)
    chat_data = chat_batches(codec, chat, long_enough(noise), length, batch, seed)
    chat_data = chain([next(chat_data)], chat_data)
    if not control_only:
        tron = Learner(TronChat(cfg).to(device), 'tronChat')
        tron_metrics = tron.metrics
        metrics = dict(config=asdict(cfg), seed=seed, batch=batch, toy=toy,
                       flops_method='training matmul estimate including triangular attention',
                       tronChat=tron_metrics)
    if match == 'flops':
        # Use the same initialization whether or not TronChat was constructed.
        torch.manual_seed(seed)
    control = Learner(Transformer(cfg).to(device), 'transformer')
    ratio = control.metrics['parameters']/tron_metrics['parameters']
    if abs(ratio-1) > .1 or control.metrics['flops_per_token'] < tron_metrics['flops_per_token']:
        raise ValueError('Check parameter match and training FLOPs before launching')
    metrics.update(match=match, transformer=control.metrics, budget_matched=False, complete=False)

    def evaluate(learner):
        learner.metrics['held_web'] = learner.stats['held_web']
        learner.metrics['held_chat'] = reply_metrics(learner.model, held_chat)
        learner.metrics['exact_by_gap'] = recall(learner.model, codec, long_enough(test_noise),
                                                 1 if toy else 32)
        return transcripts(learner.model, codec, 3 if toy else 96)

    # Split the time remaining after setup. Reserve 1,080s for evaluations,
    # checkpoint I/O and additional control replay overhead.
    ready = time.monotonic()
    half = (start+12900-ready)/2
    stages = (('web', web_data, ready+.76*half), ('chat', chat_data, ready+half))
    with (tempfile.TemporaryFile(dir=out) as web_tape,
          tempfile.TemporaryFile(dir=out) as chat_tape):
        tapes = (web_tape, chat_tape)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for (stage, stream, deadline), tape in zip(stages, tapes):
                batches = prefetch(stream, pool)
                if control_only:
                    print(f'Rebuilding {stage} tape', flush=True)
                    rebuild(tape, batches, tron_metrics[stage])
                    continue
                path = out/f'{stage}.pt'
                smoke = (1 if toy else smoke_steps) if stage == 'web' and match == 'time' else 0
                train_stage((tron, control), stage, batches, tape, deadline,
                            lambda: save(tron.model, codec, path),
                            max_pairs=2 if toy else None, smoke_steps=smoke)
                if stage == 'chat':
                    print(f"TronChat ready: /data/slate-work/.venv/bin/python -m mind.chat "
                          f"--device cpu --ckpt {path}", flush=True)
                tron.stats['held_web'] = bpb(tron.model, codec, held)

        if not control_only:
            tron_rows = evaluate(tron)
            write_samples(out/'tron_samples.txt', tron_rows)
            partial = {k: v for k, v in metrics.items() if k not in ('transformer', 'budget_matched')}
            partial.update(elapsed=time.monotonic()-start, tron_complete=True)
            write_metrics(out/'tron_metrics.json', partial)
            print('TronChat samples and metrics ready. Starting transformer.', flush=True)

        for (stage, _, _), tape, path in zip(stages, tapes, checkpoints):
            train_control(control, stage, tron_metrics[stage], tape, (length, batch),
                          math.inf if match == 'flops' else start+13650,
                          lambda: save(control.model, codec, path), match)
            control.stats['held_web'] = bpb(control.model, codec, held)

    metrics['budget_matched'] = matched(tron_metrics, control.metrics, match) and all(
        matched(tron_metrics[s], control.metrics[s], match) for s in ('web', 'chat'))
    if not metrics['budget_matched']:
        raise RuntimeError('Training budget mismatch')
    control_rows = evaluate(control)
    write_paired(paired_path, tron_rows, control_rows)
    metrics.update(complete=True, elapsed=time.monotonic()-start)
    write_metrics(metrics_path, metrics)
    return metrics


def toy_sources():
    web = ((str(i)+' the river bends here.'*24).encode() for i in count())
    chat = ([dict(role='user', content=str(i)), dict(role='assistant', content=str(i+1))]
            for i in count())
    return web, chat


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke-steps', type=int, default=24)
    parser.add_argument('--match', choices=('time', 'flops'), default='time')
    parser.add_argument('--control-only', action='store_true')
    parser.add_argument('--toy', action='store_true')
    args = parser.parse_args()
    if args.toy:
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        parser.error('The full recipe requires the prepared L4')
    torch.set_float32_matmul_precision('high')
    run(args.out, *(toy_sources() if args.toy else sources()), toy=args.toy,
        smoke_steps=args.smoke_steps, match=args.match, control_only=args.control_only)
