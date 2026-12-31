import argparse
import json
import platform
from pathlib import Path
import torch
from .data import load_mnist
from .preprocessing import deskew_center
from .trainer import choose_config, device_auto, run_train, split_indices, sync
from .report import write_report


def main():
    p = argparse.ArgumentParser(description='Tron columns and kNN episodic baseline on MNIST')
    p.add_argument('--data', required=True)
    p.add_argument('--mode', choices=('speed', 'frontier', 'accuracy', 'ablation'), required=True)
    p.add_argument('--model', choices=('tron', 'knn'), default='tron')
    p.add_argument('--seeds', default='0', help='comma-separated, all are reported')
    p.add_argument('--output', default='mnist_results')
    p.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    p.add_argument('--validation-size', type=int, default=5000)
    args = p.parse_args()
    seeds = [int(v) for v in args.seeds.split(',')]
    if not seeds or len(set(seeds)) != len(seeds):
        p.error('seeds must be a nonempty list of distinct integers')
    if args.mode == 'ablation' and args.model != 'tron':
        p.error('ablations apply to the Tron model')
    device = device_auto() if args.device == 'auto' else torch.device(args.device)
    x, y, tx, ty = load_mnist(args.data)
    train_ids, val_ids = split_indices(len(x), args.validation_size)
    print(f'Preprocessing on {device}; model={args.model}; mode={args.mode}; seeds={seeds}', flush=True)
    x = deskew_center(x.to(device))
    tx = deskew_center(tx.to(device))
    y, ty = y.to(device=device, dtype=torch.long), ty.to(device=device, dtype=torch.long)
    train_ids, val_ids = train_ids.to(device), val_ids.to(device)
    vx, vy = x[val_ids], y[val_ids]
    selection_x, selection_y = x[train_ids], y[train_ids]
    sync(device)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    result_file = out / 'results.jsonl'
    for seed in seeds:
        print(f'Selecting on held-out train data: seed {seed}', flush=True)
        config, trials = choose_config(selection_x, selection_y, vx, vy, seed, args.mode, args.model)
        arms = [('full', config)]
        if args.mode == 'ablation':
            arms += [(name + '_off', {**config, name: False}) for name in ('rewire', 'reward', 'sleep')]
        for arm, arm_config in arms:
            print(f'{arm}: {arm_config}; training and evaluating', flush=True)
            points, memory, numbers = run_train(x, y, tx, ty, seed, arm_config, args.mode)
            result = {'model': args.model, 'arm': arm, 'mode': args.mode, 'seed': seed, 'device': device.type,
                      'platform_system': platform.system(), 'platform_machine': platform.machine(),
                      'platform': platform.platform(), 'torch_version': torch.__version__,
                      'validation_split_seed': 1729, 'validation_count': len(vx),
                      'train_count': len(x), 'test_count': len(tx), 'config': arm_config,
                      'validation_trials': trials, 'checkpoints': points, 'state_bytes': memory,
                      'state_numbers': numbers, 'gradient_trained_parameters': 0}
            with result_file.open('a') as f:
                f.write(json.dumps(result, allow_nan=False) + '\n')
            write_report(result_file, out / 'REPORT_MNIST.md')
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
