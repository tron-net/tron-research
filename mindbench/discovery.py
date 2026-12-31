"""Round 12 discovery driver. Only the full run opens external data streams."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import monotonic

import torch

from . import algorithm12, circuit12, context12, curves12, efficiency12, recall12, state12
from .session12 import Session, write_json


def margin(row):
    return (row['tron']-row['transformer'])*(1 if row['higher'] else -1)


def rank(row):
    # Within each physical unit put the strongest Tron lead first.
    name = row['probe']
    if 'accuracy' in name:
        return 0, -margin(row)
    if 'BPB' in name:
        return 1, -margin(row)
    if 'nats' in name:
        return 2, -margin(row)
    return (3 if 'ms' in name else 4), -margin(row)


def summary(results):
    # Limit headline selection to predefined endpoints. Leave all rows visible.
    endpoints = {
        'quiet sensor 1024 both accuracy': 'keeping both switch settings through silence',
        'busy sensor 1024 both accuracy': 'keeping both switch settings through noise',
        'private binding 1024 both accuracy': 'remembering different answers for two users',
        'corrected binding 1024 both accuracy': 'remembering both users’ corrections',
        'latch 1024 accuracy': 'tracking a changing switch',
        'copy 1024 accuracy': 'copying a delayed symbol',
        'recall 1024 accuracy': 'recalling a value by key',
        'dyck 1024 accuracy': 'matching brackets',
        'parity 1024 accuracy': 'parity',
        'count 1024 accuracy': 'tracking the majority',
        'mod5 1024 accuracy': 'addition modulo five',
        'chat exact gap 0 (accuracy)': 'immediate exact chat recall',
        'cuda decode 16384 median_ms': 'GPU decode speed',
        'cpu decode 16384 median_ms': 'CPU decode speed',
    }
    for domain in ('web', 'python'):
        endpoints.update({
            f'{domain} repeat gain after window BPB': f'benefit from rereading {domain} beyond the window',
            f'{domain} at 6,000,000 tokens (BPB)': f'{domain} prediction after 6M tokens',
            f'{domain} first BPB': f'first-pass {domain} prediction',
            f'{domain} remote gain BPB': f'benefit from older {domain} history',
        })
    good, bad = [], []
    for row in results:
        name = row['probe']
        if name not in endpoints:
            continue
        diff = margin(row)
        threshold = (.05 if 'accuracy' in name else .005 if 'BPB' in name
                     else .1*row['transformer'])
        if abs(diff) >= threshold:
            (good if diff > 0 else bad).append(endpoints[name])
    return [
        '## What Tron is good at', '',
        ('Tron led on ' + ', '.join(good) + '.' if good else
         'No clear lead on the selected endpoints.'),
        'Its recurrent state can carry information beyond the control window. '
        'Useful retention requires evidence on the delayed tasks or the remote gain rows.', '',
        '## What Tron is not good at', '',
        ('Tron trailed on ' + ', '.join(bad) + '.' if bad else
         'No clear deficit on the selected endpoints.'),
        'These summaries screen 16× accuracy and immediate exact recall at 5 percentage points, '
        'first, remote and repeat BPB and 6M BPB at 0.005, and 16k latency at 10%. '
        'These are descriptive cutoffs. Small samples and multiple comparisons warrant replication.', '',
    ]


def diagnosis(records):
    lines = ['## Where recall fails', '']
    for gap, pair in records.items():
        cases = pair['tron']
        def avg(key):
            return mean(c[key] for c in cases)
        lines.append(f"- At gap {gap}, Tron got the first token containing letters right {avg('initial_letter'):.1%}, "
                     f"spelled the entire reply correctly {avg('spelling'):.1%}, "
                     f"and the end marker right {avg('terminator'):.1%} with a gold prefix. "
                     f"Changing the name cost {avg('name_advantage_nats'):.4g} nats on the true "
                     f"name. Swapping only the plastic state cost {avg('column_swap_cost_nats'):.4g} nats.")
    lines += ['', 'With exactly the same new names at gap zero, switching from a held '
              'paraphrase to wording seen during training gave these exact scores.', '']
    for arm, cases in records['0'].items():
        lines.append(f"- {arm} went from {mean(c['paraphrase_exact'] for c in cases):.1%} "
                     f"to {mean(c['familiar_exact'] for c in cases):.1%}.")
    lines.extend(['', 'A positive name effect alongside low exact recall suggests partial sensitivity. '
                  'Near-zero effects suggest the prediction barely uses the fact. A small column effect '
                  'alone cannot rule out information carried through earlier layer activations. '
                  'The first token can be a shared space. The Hebbian result is a separately trained '
                  'synthetic variant. Its score does not establish a chat fix.', ''])
    return lines


def interventions(ctx):
    def read(name):
        return json.loads((ctx.out/f'{name}.json').read_text())['details']

    lines = ['## Which paths mattered?', '',
             'A positive cost means forcing the change hurt prediction. Each intervention '
             'uses the same frozen model and text. Removing a path can put other layers '
             'outside their training distribution.', '']
    for domain, result in read('circuit').items():
        cost = result['cost_bpb']
        lines.append(f"- On {domain}, the gate requested a second pass on "
                     f"{result['second_pass_fraction']:.1%} of tokens. Forcing one or two "
                     f"passes cost {cost['one_pass']:+.4f} or {cost['two_passes']:+.4f} BPB. "
                     f"Bypassing logic cost {cost['no_logic']:+.4f} BPB. "
                     f"Disabling inhibition cost {cost['no_inhibition']:+.4f} BPB. "
                     f"Bypassing columns cost {cost['no_columns']:+.4f} BPB.")
    lines += ['', 'Two histories require different answers to the same later inputs. '
              'At 1,024 ticks the 64-token control has identical inputs in both lanes. '
              'It cannot get both right. Inspect single-answer accuracy too.', '']
    for key, runs in read('sessions').items():
        if key.endswith('1024'):
            def rate(metric):
                return mean(r['tron'][metric] for r in runs)
            lines.append(f"- {key} single answers with Tron were {rate('correct'):.1%} correct, "
                         f"{rate('swapped'):.1%} with exchanged state, {rate('reset'):.1%} after reset, "
                         f"{rate('clear_columns'):.1%} after clearing columns alone and "
                         f"{rate('clear_planes'):.1%} after clearing plane history, "
                         f"{rate('clear_registers'):.1%} after clearing just the registers and "
                         f"{rate('clear_lags'):.1%} after clearing just the lag.")
    lines += ['', 'A useful private memory should beat reset and exchanged histories. '
              'These tests assume the caller already separates users. They cannot establish '
              'privacy or resistance to forgetting during retraining.', '']
    lines += ['### Does the modified memory help?', '',
              'The modified arm replaces the columns and trains from scratch. Random guesses '
              'among the eight possible values average 12.5%. All arms can also predict '
              'out-of-set symbols. The main table always compares stock Tron to the control.', '']
    runs = read('algorithm')['records']['recall']
    for length in ('64', '256', '1024'):
        def accuracy(key):
            return mean(r['accuracy'][length][key] for r in runs)
        lines.append(f"- At {length} ticks the Hebbian arm scored {accuracy('hebbian'):.1%}, "
                     f"stock Tron {accuracy('tron'):.1%} and the transformer {accuracy('transformer'):.1%}.")
    for length in (64, 1024):
        sessions = read('sessions')
        before, after = [mean(r['hebbian']['correct'] for r in sessions[f'{label} binding {length}'])
                         for label in ('private', 'corrected')]
        lines.append(f"- At {length} ticks the Hebbian arm scored {before:.1%} on one-time "
                     f"bindings and {after:.1%} on revised bindings.")
    lines.append('')
    if not ctx.toy:
        lines += ['### Learning from limited data', '']
        for domain in ('web', 'python'):
            points = read('curves_'+domain)['points']
            previous = None
            changes = []
            for n, records in points.items():
                run = next(row for row in records if row['seed'] == 11)
                gap = run['transformer']['bpb']-run['tron']['bpb']
                if previous and gap*previous[1] < 0:
                    changes.append(f"{previous[0]}–{int(n)//1000000}M")
                if gap:
                    previous = int(n)//1000000, gap
            shifts = ', '.join(changes) if changes else 'none observed'
            lines.append(f"- For {domain}, seed 11 changed leader in these token intervals — {shifts}. "
                         f"At 30M the signed Tron advantage was {gap:+.4f} BPB.")
        lines += ['', 'Only seed 11 covers all budgets. A change of leader between two '
                  'measurements does not identify a precise crossover.', '']
    return lines


def report(ctx, complete):
    records = [json.loads(p.read_text()) for p in sorted(ctx.out.glob('*.json'))
               if p.name != 'status.json']
    rows = sorted([r for record in records for r in record['rows']], key=rank)
    title = 'Round 12 capabilities' if complete else 'INCOMPLETE Round 12 discovery'
    if ctx.toy:
        title += ' — CPU fixture only, no capability claims'
    lines = ['# '+title, '',
             'Ranked by signed advantage within units. Positive margins favor Tron. '
             'Winners are observed point estimates. Arrows show the preferred direction. '
             'Accuracy is a fraction. BPB means bits per byte. A smaller corruption penalty '
             'can coexist with worse absolute BPB. Synthetic tasks use a 64-tick training '
             'window. The R11 language control has a 512-token window.', '',
             '| Probe | Tron | Transformer | Winner | Margin | Notes |',
             '|---|---:|---:|---|---:|---|']
    for row in rows:
        d = margin(row)
        winner = 'Tie' if abs(d) < 1e-6 else 'Tron' if d > 0 else 'Transformer'
        arrow = '↑' if row['higher'] else '↓'
        lines.append(f"| {row['probe']} {arrow} | {row['tron']:.6g} | {row['transformer']:.6g} "
                     f"| {winner} | {d:+.5g} | {row['notes']} |")
    lines.append('')
    if complete:
        if not ctx.toy:
            lines.extend(summary(rows))
        lines.extend(interventions(ctx))
        lines.extend(diagnosis(json.loads((ctx.out/'recall.json').read_text())['details']))
    lines.extend(['## Promising directions', '',
                  'Replicate the strongest leads on new seeds and longer, independent streams. '
                  'Test a hybrid that lets local attention copy recent details and learns a gate '
                  'to read a persistent Tron state for older events. Compare against both parents '
                  'under the same budget and ablate the state at session boundaries.', '',
                  'Both APIs have bounded carry. The transformer recomputes a rolling window from IDs. '
                  'Latency applies to these implementations. Training costs use estimated matrix FLOPs. '
                  'Position bins differ in content. Read remote gains and repeat controls before '
                  'attributing a change to adaptation. See V4_ROUND12.md for protocols.', ''])
    lines.append(Path(__file__).with_name('theory12.md').read_text())
    path = ctx.out/'CAPABILITIES.md'
    tmp = path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines))
    tmp.replace(path)


def run(out, old, toy):
    if not toy and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError('Round 12 requires bf16 CUDA')
    torch.set_num_threads(1 if toy else 4)
    out.mkdir(parents=True)
    ctx = Session(out, old, toy)
    status = dict(complete=False, toy=toy, torch=str(torch.__version__),
                  hardware='cpu' if toy else torch.cuda.get_device_name(), timings={})
    # Initial seconds are planning estimates. Curves use r11 paired wall rates.
    plan = [(efficiency12, 100), (recall12, 180), (circuit12, 100),
            (algorithm12, 1400), (state12, 100), (context12, 650),
            (curves12, 155*60*72/273.6+300)]
    for i, (module, _) in enumerate(plan):
        name = module.__name__.split('.')[-1]
        status['active'] = name
        write_json(out/'status.json', status)
        start = monotonic()
        remaining = sum(s for _, s in plan[i:])
        print(f'[{i+1}/{len(plan)}] {name} starting' +
              ('' if toy else f' planning ETA {remaining/60:.1f} min, see measured stage ETAs'),
              flush=True)
        try:
            module.run(ctx)
        finally:
            status['timings'][name] = monotonic()-start
            write_json(out/'status.json', status)
            report(ctx, False)
    status.update(active=None, elapsed=monotonic()-ctx.start, complete=True)
    report(ctx, True)
    write_json(out/'status.json', status)
    print(f"Finished in {status['elapsed']:.1f}s. See {out/'CAPABILITIES.md'}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--old', type=Path, default=Path('/data/slate-work/runs/slate-v4/tronchat-r11'))
    parser.add_argument('--toy', action='store_true')
    args = parser.parse_args()
    run(args.out, args.old, args.toy)
