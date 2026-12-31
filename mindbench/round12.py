"""Single-device, equal-token Round 12 screen and confirmation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import tempfile
from time import monotonic

import torch

from mind.chat import load
from mind.fast import ARMS, FastConfig, FastTron
from mind.filters import Codec
from mind.model import Config, Transformer
from .curriculum import batches, windows
from .evaluate import bpb, recall, reply_metrics, transcripts, write_paired, write_samples
from .run import Learner, prefetch, record_pair, save, toy_sources, write_metrics
from .streams import documents, prepare, split_chat

CONTROL = 'transformer'
STAGES = ('web', 'chat')


def block(layer, x):
    return layer(x, None, carry=False)


def objective(logits, y):
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), y.flatten())


class Trainer(Learner):
    """Amortize scalar transfers across updates. Flush before logging or saving."""
    def __init__(self, model, name, kernels):
        super().__init__(model, name)
        self.kernels = kernels
        self.pending = []
        self.fast = isinstance(model, FastTron)
        self.metrics['schedule'] = dict(web=.00095 if self.fast else .0006,
                                        chat=.00012 if self.fast else .00015,
                                        warmup=150 if self.fast else 100,
                                        floor=.1 if self.fast else .2)

    def update(self, pair, progress):
        x, y = (v.to(self.device, dtype=torch.long, non_blocking=True) for v in pair)
        stats = self.stats
        schedule = self.metrics['schedule']
        warmup = min(1., (stats['steps']+1)/schedule['warmup'])
        decay = (1+math.cos(math.pi*progress))/2
        lr = schedule[self.stage]*warmup*(schedule['floor']+(1-schedule['floor'])*decay)
        for group in self.opt.param_groups:
            group['lr'] = lr
        self.opt.zero_grad(set_to_none=True)
        # Avoid recompiling for a single short remainder at a stage boundary.
        forward, criterion = self.kernels if x.numel() == 12288 else (block, objective)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            logits = self.model.training_logits(x, forward) if self.fast else self.model(x)[0]
            loss = criterion(logits, y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.opt.step()
        self.pending.append(torch.stack((loss.detach(), norm.detach())))
        stats['steps'] += 1
        targets = int((pair[1] != -100).sum())
        for record in (stats, self.metrics):
            record['tokens'] += x.numel()
            record['targets'] += targets
            record['training_flops'] += x.numel()*self.metrics['flops_per_token']

    def flush(self):
        if self.pending:
            values = torch.stack(self.pending).cpu()
            self.pending.clear()
            if not values.isfinite().all():
                raise FloatingPointError(f'{self.name} {self.stage} loss or gradient norm')
            self.stats['last_loss'] = values[-1, 0].item()


def likelihood(metrics):
    metrics['loss'] = metrics['bpb']*math.log(2)*metrics['bytes']/metrics['tokens']
    metrics['ppl'] = math.exp(metrics['loss'])
    return metrics


def score(result):
    # Penalize seconds over the target at a rate of .01 BPB per 10% overrun.
    return result['web']['held_web']['bpb'] + .1*max(0, 90000/result['tokens_per_second']-1)


def rank(out, results):
    order = sorted(results, key=lambda k: score(results[k]))
    gaps = list(results[order[0]]['exact_by_gap'])
    columns = ['arm', 'score', 'web BPB', 'web PPL', 'chat BPB', 'chat PPL',
               'web BPB after chat', 'tok/s', 'MFLOPs/token'] + [f'gap {g}' for g in gaps]
    lines = ['Score adds 0.01 BPB per 10% excess training time over 90k tok/s.',
             '', '|'+'|'.join(columns)+'|', '|---|'+'---:|'*(len(columns)-1)]
    for arm in order:
        m = results[arm]
        web, chat = m['web']['held_web'], m['held_chat']
        rates = '|'.join(f"{m['exact_by_gap'][g]['accuracy']:.2%}" for g in gaps)
        lines.append(f"|{arm}|{score(m):.5f}|{web['bpb']:.5f}|{web['ppl']:.3f}|"
                     f"{chat['bpb']:.5f}|{chat['ppl']:.3f}|{m['held_web']['bpb']:.5f}|"
                     f"{m['tokens_per_second']:.0f}|{m['flops_per_token']/1e6:.3f}|{rates}|")
    (out/'screen_table.md').write_text('\n'.join(lines)+'\n')
    return next(k for k in order if k != CONTROL)


def setup(old, toy):
    if toy:
        web, chat = toy_sources()
        return web, chat, None, None
    from datasets import load_dataset
    web = documents('fineweb')
    ds = load_dataset('HuggingFaceTB/smol-smoltalk', split='train', streaming=True)
    chat = (row['messages'] for row in ds)
    codec = Codec(torch.load(old/'chat.pt', map_location='cpu', weights_only=True)['codec'])
    metrics = json.loads((old/'metrics_eqflops.json').read_text())
    if not (old/'transformer-eqflops.pt').is_file():
        raise FileNotFoundError(old/'transformer-eqflops.pt')
    if codec.end != 8192 or not metrics['complete'] or not metrics['budget_matched']:
        raise ValueError('Expected completed r11e and shared BPE')
    return web, chat, codec, metrics['transformer']


def train(learner, stage, stream, budget, context, path, codec, tape, expected):
    learner.begin(stage)
    arm = learner.name
    digest = hashlib.sha256()
    start = last_save = last_log = monotonic()
    stats = learner.stats
    for x, y in stream:
        remaining = budget-stats['tokens']
        if remaining < x.numel():
            # r11 counts are multiples of 4096, not necessarily of 12288.
            x, y = (v[:, :remaining//context] for v in windows((x, y), context))
        if expected is None:
            record_pair(tape, (x, y), digest)
        else:
            digest.update(torch.stack((x, y)).numpy().tobytes())
        pair = windows((x, y), context) if arm == CONTROL else (x, y)
        learner.update(pair, stats['tokens']/budget)
        now = monotonic()
        done = stats['tokens'] == budget
        if (done or len(learner.pending) >= 16 or stats['steps'] == 1
                or now-last_log >= 30 or now-last_save >= 300):
            learner.flush()
            now = monotonic()
        if now-last_save >= 300 or done:
            save(learner.model, codec, path/f'{stage}.pt')
            last_save = now
        if stats['steps'] == 1 or now-last_log >= 30 or done:
            rate = stats['tokens']/(now-start)
            line = (f"{path.parent.name}/{arm}/{stage} step={stats['steps']} "
                  f"loss={stats['last_loss']:.4f} tok/s={rate:.0f} "
                  f"stage ETA={(budget-stats['tokens'])/rate:.0f}s")
            print(line, flush=True)
            with (path/'progress.log').open('a') as log:
                print(line, file=log)
            last_log = now
        if done:
            break
    stats['elapsed'] = monotonic()-start
    stats['wall_seconds'] = stats['elapsed']
    learner.metrics['wall_seconds'] += stats['elapsed']
    stats['tokens_per_second'] = stats['tokens']/stats['elapsed']
    stats['sha256'] = digest.hexdigest()
    if stats['tokens'] != budget or stats['replay_steps']:
        raise RuntimeError('Incomplete single pass')
    if expected and any(stats[k] != expected[k] for k in ('sha256', 'targets', 'tokens')):
        raise RuntimeError('Training stream mismatch')


def read_tape(file, context, batch):
    size = 3*context*batch
    file.seek(0)
    while raw := file.read(size*8):
        length = 3*context if len(raw) == size*8 else context
        yield torch.frombuffer(bytearray(raw), dtype=torch.int32).view(2, length, -1).unbind()


def experiment(root, old, arms, toy, full, kernels, screen=None):
    out = root/('full' if full else 'screen')
    out.mkdir()
    web, chat, codec, reference = setup(old, toy)
    codec, held, sample, docs = prepare(web, toy, codec=codec)
    context, batch = (128, 2) if toy else (512, 8)
    replies, dialogs = split_chat(codec, iter(chat), context, 1 if toy else 256)
    def noise(items):
        ids = codec.encode('\n'.join(d.decode() for d in items))
        return ids*(1+(3*context+128)//len(ids))
    training, test = noise(sample[:32]), noise(held)
    if toy:
        budgets = [context*batch*4, context*batch*3]
    else:
        counts = dict(bytes=sum(n for _, _, n in replies), replies=len(replies),
                      tokens=sum(len(r) for _, r, _ in replies))
        if any(reference['held_chat'][k] != v for k, v in counts.items()):
            raise ValueError('Chat split changed')
        budgets = [reference[s]['tokens'] for s in STAGES]
        if any(reference[s]['replay_steps'] or reference[s]['tokens'] % 4096 for s in STAGES):
            raise ValueError('Expected single-pass r11e reference')
        if any(abs(n-target)>100000 for n, target in zip(budgets, (210700000, 62900000))):
            raise ValueError(f'Unexpected r11 budgets {budgets}')
        if not full:
            budgets = [round(25e6*n/sum(budgets)/12288)*12288 for n in budgets]
    if screen:
        estimate = sum(budget/screen[arm][stage]['tokens_per_second']
                       for arm in arms for stage, budget in zip(STAGES, budgets))
        print(f'Full training ETA from screen rates {estimate/60:.1f} min plus evaluations', flush=True)
    results = {}
    device = 'cpu' if toy else 'cuda'
    with (tempfile.TemporaryFile(dir=out) as webfile,
          tempfile.TemporaryFile(dir=out) as chatfile,
          ThreadPoolExecutor(max_workers=1) as pool):
        for arm in arms:
            start = monotonic()
            torch.manual_seed(11)
            path = out/arm
            path.mkdir()
            dims = dict(vocab=codec.end+1, context=context, width=32 if toy else 512,
                        layers=2 if toy else 8)
            if arm == CONTROL:
                model = Transformer(Config(**dims, inner=224 if toy else 2816))
            else:
                model = FastTron(FastConfig(**dims, inner=160 if toy else 2560, arm=arm))
            learner = Trainer(model.to(device), arm, kernels)
            m = learner.metrics
            m.update(match='flops', arm=arm, seed=11, complete=False,
                     flops_method='training matmul estimate including triangular attention and tiled memory')
            if not toy and (abs(m['parameters']/36200000-1) > .1 or m['flops_per_token'] > 228100000):
                raise ValueError(m)
            if not toy and not full and arm != CONTROL:
                # Compile both block variants on synthetic IDs, without any updates.
                print(f'Preparing compiled kernels for {arm}', flush=True)
                dummy = torch.zeros((3*context, batch), dtype=torch.long, device=device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    warm = kernels[1](model.training_logits(dummy, kernels[0]), dummy)
                warm.backward()
                model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                del warm, dummy
            for stage, budget, source, tape in zip(STAGES, budgets, (docs, dialogs), (webfile, chatfile)):
                expected = results[arms[0]][stage] if results else None
                if budget % context:
                    raise ValueError(budget)
                stream = (read_tape(tape, context, batch) if expected else
                          batches(stage, codec, source, training, context, batch,
                                  math.ceil(budget/(3*context*batch))))
                train(learner, stage, prefetch(stream, pool), budget, context, path, codec, tape, expected)
                learner.stats['held_web'] = likelihood(bpb(model, codec, held))
                if reference and any(learner.stats['held_web'][key] != reference['held_web'][key]
                                     for key in ('tokens', 'bytes')):
                    raise ValueError('Web holdout changed')
                write_metrics(path/'metrics.json', m)
            m.update(held_web=learner.stats['held_web'], held_chat=likelihood(reply_metrics(model, replies)),
                     tokens_per_second=m['tokens']/m['wall_seconds'],
                     exact_by_gap=recall(model, codec, test, 1 if toy else 32))
            if not math.isfinite(score(m)+m['held_web']['bpb']+m['web']['held_web']['bpb']):
                raise FloatingPointError(arm)
            m['through_eval_seconds'] = monotonic()-start
            if full:
                rows = transcripts(model, codec, 3 if toy else 96)
                if arm == CONTROL:
                    write_paired(root/'side_by_side_matched.txt', winner_rows, rows)
                else:
                    winner_rows = rows
                    write_samples(root/'tron_samples.txt', rows)
            m.update(complete=True, elapsed=monotonic()-start)
            write_metrics(path/'metrics.json', m)
            results[arm] = m
            del learner, model
    if full:
        baseline, prior = load(out/CONTROL/'chat.pt' if toy else old/'transformer-eqflops.pt', device)
        if prior.spec != codec.spec or not isinstance(baseline, Transformer):
            raise ValueError('Incompatible historical baseline')
        write_paired(root/'side_by_side.txt', winner_rows, transcripts(baseline, codec, 3 if toy else 96))
    return results


def comparison(tron, control):
    def measures(m):
        return dict(web=m['web']['held_web'], chat=m['held_chat'], retention=m['held_web'])
    a, b = measures(tron), measures(control)
    language = {key: a[key]['bpb'] < b[key]['bpb'] for key in a}
    control_rates = {str(g): v['accuracy'] for g, v in control['exact_by_gap'].items()}
    gaps = {str(g): v['accuracy'] > control_rates[str(g)]
            for g, v in tron['exact_by_gap'].items()}
    checks = dict(web=language['web'], chat=language['chat'],
                  compute=tron['flops_per_token'] < min(228100000, control['flops_per_token']),
                  parameters=tron['parameters'] <= 1.1*36200000,
                  wall=tron['elapsed'] <= 51*60, throughput=tron['tokens_per_second'] >= 90000)
    return dict(criteria=checks, win=all(checks.values()), better_retention=language['retention'],
                better_recall=gaps, bpb_delta={k: a[k]['bpb']-b[k]['bpb'] for k in a})


def summarize(root, old, full, winner, toy):
    tron, control = full[winner], full[CONTROL]
    matched = all(tron[s]['tokens'] == control[s]['tokens']
                  and tron[s]['sha256'] == control[s]['sha256']
                  and tron[s]['training_flops'] <= control[s]['training_flops'] for s in STAGES)
    if not matched:
        raise RuntimeError('Failed equal-token FLOP match')
    report = dict(budget_matched=matched, matched=comparison(tron, control))
    if not toy:
        historical = json.loads((old/'metrics_eqflops.json').read_text())['transformer']
        for metric in (historical['web']['held_web'], historical['held_web'], historical['held_chat']):
            likelihood(metric)
        report.update(r11e=historical, historical=comparison(tron, historical))
    write_metrics(root/'comparison.json', report)
    return report


def run(root, old, toy=False):
    start = monotonic()
    if toy:
        torch.set_num_threads(1)
    elif not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expected bf16 CUDA')
    root.mkdir(parents=True, exist_ok=True)
    kernels = (block, objective) if toy else tuple(
        torch.compile(fn, fullgraph=True, dynamic=False) for fn in (block, objective))
    screen = experiment(root, old, (*ARMS, CONTROL), toy, False, kernels)
    screen_seconds = monotonic()-start
    print(f'Screen elapsed {screen_seconds/60:.1f} min', flush=True)
    winner = rank(root, screen)
    print('Full run winner', winner, flush=True)
    full = experiment(root, old, (winner, CONTROL), toy, True, kernels, screen)
    summary = summarize(root, old, full, winner, toy)
    write_metrics(root/'metrics.json', dict(complete=True, winner=winner, screen=screen,
                                           screen_seconds=screen_seconds, comparison=summary,
                                           full=full, elapsed=monotonic()-start, toy=toy))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--old', required=True, type=Path)
    p.add_argument('--match', required=True, choices=['flops'])
    p.add_argument('--toy', action='store_true')
    args = p.parse_args()
    run(args.out, args.old, args.toy)
