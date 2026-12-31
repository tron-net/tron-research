"""Validation-only selection and synchronized training and inference clocks."""
import time
import torch
from .model import EpisodicField
from .columns import PlasticColumns


def device_auto():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def sync(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize(device)


def split_indices(n, validation_size=5000):
    if not 0 < validation_size < n:
        raise ValueError('validation size must be between zero and training count')
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1729))
    return perm[validation_size:], perm[:validation_size]


def permutation(n, seed, device):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(device)


def new_model(n, config, device, seed=0):
    if config.get('model', 'knn') == 'knn':
        return EpisodicField(n, config['resolution'], config['edge_weight'], device)
    if config['model'] != 'tron':
        raise ValueError('unknown model')
    keys = ('columns_per_class', 'roots', 'rate', 'reward_rate', 'rewire', 'reward', 'sleep', 'batch_size')
    return PlasticColumns(device, seed=seed, **{k: config[k] for k in keys})


def accuracy(model, x, y, k=None):
    prediction = model.predict(x, k) if isinstance(model, EpisodicField) else model.predict(x)
    return int((prediction == y).sum().item()) / len(y)


def choose_config(x, y, vx, vy, seed, mode, model_kind='knn'):
    order = permutation(len(x), seed, x.device)
    trials = []
    if model_kind == 'knn':
        candidates = [(14, 0.0), (14, 0.5)]
        if mode == 'accuracy':
            candidates.append((28, 0.0))
        for resolution, edge in candidates:
            config = {'model': 'knn', 'resolution': resolution, 'edge_weight': edge}
            model = new_model(len(x), config, x.device, seed)
            for ids in order.split(4096):
                model.write(x[ids], y[ids])
            for k in (1, 3):
                if len(x) >= k:
                    trials.append({**config, 'k': k, 'validation_accuracy': accuracy(model, vx, vy, k)})
    elif model_kind == 'tron':
        for columns, roots in ((8, 32), (16, 64)):
            config = {'model': 'tron', 'columns_per_class': columns, 'roots': roots,
                      'rate': .35, 'reward_rate': .08, 'rewire': True,
                      'reward': True, 'sleep': True, 'batch_size': 256}
            model = new_model(len(x), config, x.device, seed)
            for ids in order.split(config['batch_size']):
                model.write(x[ids], y[ids])
            trials.append({**config, 'validation_accuracy': accuracy(model, vx, vy)})
    else:
        raise ValueError('unknown model')
    if not trials:
        raise ValueError('at least one training image is required')
    return max(trials, key=lambda trial: trial['validation_accuracy']), trials


def checkpoints(n):
    return sorted(set(min(n, v) for v in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, n)))


def run_train(x, y, tx, ty, seed, config, mode):
    order = permutation(len(x), seed, x.device)
    model = new_model(len(x), config, x.device, seed)
    schedule = checkpoints(len(x)) if mode == 'frontier' else [len(x)]
    elapsed, previous, records = 0.0, 0, []
    for end in schedule:
        sync(x.device)
        start = time.perf_counter()
        ids = order[previous:end]
        model.write(x[ids], y[ids])
        sync(x.device)
        elapsed += time.perf_counter() - start
        sync(x.device)
        start = time.perf_counter()
        pred = model.predict(tx, config['k']) if isinstance(model, EpisodicField) else model.predict(tx)
        sync(x.device)
        inference = time.perf_counter() - start
        score = int((pred == ty).sum().item()) / len(ty)
        records.append({'examples': end, 'train_seconds': elapsed, 'test_accuracy': score,
                        'inference_seconds': inference, 'inference_ms_per_10k': inference * 1000 * 10000 / len(ty)})
        previous = end
    return records, model.state_bytes(), sum(t.numel() for t in model.state_tensors()) if isinstance(model, PlasticColumns) else model.keys.numel() + model.norms.numel() + model.labels.numel()
