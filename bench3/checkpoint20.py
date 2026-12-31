"""Atomic training checkpoint primitive for future Round 20 orchestration."""
import random
from pathlib import Path
import torch
from .round13 import _atomic_torch_save

SCHEMA = 1


def save(path, *, model, optimizer, manifest, progress):
    record = {'schema': SCHEMA, 'manifest': manifest, 'progress': progress,
              'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
              'torch_rng': torch.get_rng_state(), 'python_rng': random.getstate()}
    if torch.cuda.is_available():
        record['cuda_rng'] = torch.cuda.get_rng_state_all()
    _atomic_torch_save(Path(path), record)


def load(path, *, model, optimizer, manifest):
    record = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(record, dict) or record.get('schema') != SCHEMA or record.get('manifest') != manifest:
        raise ValueError('checkpoint schema or manifest mismatch')
    required = {'model','optimizer','torch_rng','python_rng','progress'}
    if not required.issubset(record):
        raise ValueError('checkpoint is incomplete')
    model.load_state_dict(record['model'], strict=True)
    optimizer.load_state_dict(record['optimizer'])
    torch.set_rng_state(record['torch_rng'])
    random.setstate(record['python_rng'])
    if 'cuda_rng' in record:
        if not torch.cuda.is_available():
            raise ValueError('CUDA RNG state present on a host without CUDA')
        torch.cuda.set_rng_state_all(record['cuda_rng'])
    return record['progress']
