"""Write an auditable report from append-only experiment records."""
import json
from pathlib import Path


def write_report(results_path, report_path):
    records = [json.loads(s) for s in Path(results_path).read_text().splitlines() if s.strip()]
    lines = ['# Tron MNIST results', '',
             'Reference: [mnistmaxxing](https://github.com/diegoasua/mnistmaxxing) reports 99.33% in 0.976–0.998 s of M2 MacBook Air training; its inference time is not reported here. No end-to-end speed comparison can be established without the reference inference measurement.', '',
             'Training and inference are synchronized and timed separately. Inference is normalized to ms per 10,000 images (actual test count is listed below); the synthetic-data normalization is not an MNIST measurement. Preprocessing, configuration selection, and evaluation are excluded from training. Frontier times sum timed segments; their checkpoints are upper bounds and segmentation changes mini-batches.', '',
             'The kNN episodic baseline stores examples and scans them at inference. It is not Tron and is not eligible for a Tron record claim. Test results do not select configurations, seeds, or stopping points.', '',
             '## Runs and ablations', '',
             '| Model | Mode / arm | Seed | Device | Validation | Train ms | Inference ms / 10k | Test | State numbers | State MiB |',
             '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        p = r['checkpoints'][-1]
        name = 'kNN episodic baseline' if r['model'] == 'knn' else 'Tron columns'
        lines.append(f"| {name} | {r['mode']} / {r['arm']} | {r['seed']} | {r['device']} | {100*r['config']['validation_accuracy']:.2f}% | {p['train_seconds']*1000:.3f} | {p['inference_ms_per_10k']:.3f} | {100*p['test_accuracy']:.2f}% | {r['state_numbers']} | {r['state_bytes']/1048576:.3f} |")
    lines += ['', 'Ablation arms reuse the full model configuration selected on the training holdout and differ only in the named mechanism; each is trained from scratch with the same seed.', '',
              '## Frontier', '', '| Model | Seed | 97% | 98% | 99% | 99.33% | @ 10 ms | @ 100 ms | @ 1 s |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        if r['mode'] != 'frontier':
            continue
        points = r['checkpoints']
        times = []
        for target in (.97, .98, .99, .9933):
            hits = [p['train_seconds'] for p in points if p['test_accuracy'] >= target]
            times.append(f'{min(hits)*1000:.3f} ms' if hits else 'not observed')
        scores = []
        for budget in (.01, .1, 1.):
            hits = [p for p in points if p['train_seconds'] <= budget]
            scores.append(f"{100*hits[-1]['test_accuracy']:.2f}%" if hits else 'not sampled')
        name = 'kNN episodic baseline' if r['model'] == 'knn' else 'Tron columns'
        lines.append('| ' + ' | '.join([name, str(r['seed']), *times, *scores]) + ' |')
    for kind, name in (('tron', 'Tron columns'), ('knn', 'kNN episodic baseline')):
        runs = [r for r in records if r['model'] == kind and r['mode'] == 'frontier']
        if not runs:
            continue
        points = [p for r in runs for p in r['checkpoints']]
        times = []
        for target in (.97, .98, .99, .9933):
            hits = [p['train_seconds'] for p in points if p['test_accuracy'] >= target]
            times.append(f'{min(hits)*1000:.3f} ms' if hits else 'not observed')
        scores = []
        for budget in (.01, .1, 1.):
            eligible = [[p for p in r['checkpoints'] if p['train_seconds'] <= budget] for r in runs]
            hits = [ps[-1]['test_accuracy'] for ps in eligible if ps]
            scores.append(f'{100*max(hits):.2f}%' if hits else 'not sampled')
        lines.append('| ' + ' | '.join([name, 'Best observed', *times, *scores]) + ' |')
    lines += ['', 'Best-observed rows summarize the reported seeds descriptively; seeds are not selected on test accuracy.', '', '## Record comparison', '']
    speed = [r for r in records if r['model'] == 'tron' and r['mode'] == 'speed' and r['train_count'] == 60000 and r['test_count'] == 10000 and r['checkpoints'][-1]['test_accuracy'] >= .9933]
    if not speed:
        lines.append('No full-size Tron speed run reached 99.33%; no speed record is established. The reference training time is 0.976–0.998 s and its inference time is unavailable; see the run table for this experiment’s training and inference times.')
    else:
        for r in speed:
            p = r['checkpoints'][-1]
            lines.append(f"Tron seed {r['seed']}: training {p['train_seconds']:.6f} s; inference {p['inference_ms_per_10k']:.3f} ms / 10k; test {p['test_accuracy']*100:.2f}%. Reference: training 0.976–0.998 s; inference unavailable. Verify dataset identity and Mac model; an end-to-end speed record cannot be assessed from the reference data.")
    lines += ['', '## Accuracy comparison', '']
    if records:
        highest = max(records, key=lambda r: r['checkpoints'][-1]['test_accuracy'])
        lines.append(f"Best observed final accuracy: {100*highest['checkpoints'][-1]['test_accuracy']:.2f}% ({highest['model']}, {highest['mode']}, seed {highest['seed']}, {highest['test_count']} test examples). The request cites ~99.87% as a published comparison, not independently verified here.")
    lines += ['', '## Configurations and environment', '']
    for r in records:
        lines.append(f"- {r['model']} {r['mode']} / {r['arm']}, seed {r['seed']}: {r['platform']}; PyTorch {r['torch_version']}; {r['train_count']} train, {r['validation_count']} holdout (split seed {r['validation_split_seed']}), {r['test_count']} test; zero gradient-trained parameters. Selected/arm config: `{json.dumps(r['config'], sort_keys=True)}`. All validation trials: `{json.dumps(r['validation_trials'], sort_keys=True)}`.")
    Path(report_path).write_text('\n'.join(lines) + '\n')
