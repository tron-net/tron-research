"""Strict local IDX reader. No implicit network access."""
from pathlib import Path
import gzip
import struct
import torch


def _read(path):
    path = Path(path)
    if not path.exists() and Path(str(path) + '.gz').exists():
        path = Path(str(path) + '.gz')
    with (gzip.open(path, 'rb') if path.suffix == '.gz' else path.open('rb')) as f:
        return f.read()


def load_idx(path, dimensions):
    raw = _read(path)
    header = 4 + 4 * dimensions
    if len(raw) < header:
        raise ValueError(f'truncated IDX header: {path}')
    magic = struct.unpack_from('>I', raw)[0]
    if magic != 0x800 + dimensions:
        raise ValueError(f'invalid IDX magic: {path}')
    shape = struct.unpack_from('>' + 'I' * dimensions, raw, 4)
    size = 1
    for n in shape:
        size *= n
    if any(n == 0 for n in shape) or len(raw) != header + size:
        raise ValueError(f'invalid IDX length or shape: {path}')
    return torch.frombuffer(bytearray(raw[header:]), dtype=torch.uint8).reshape(shape)


def load_mnist(data):
    root = Path(data)
    for candidate in (root, root / 'raw', root / 'MNIST' / 'raw'):
        if (candidate / 'train-images-idx3-ubyte').exists() or (candidate / 'train-images-idx3-ubyte.gz').exists():
            root = candidate
            break
    train_x = load_idx(root / 'train-images-idx3-ubyte', 3)
    train_y = load_idx(root / 'train-labels-idx1-ubyte', 1)
    test_x = load_idx(root / 't10k-images-idx3-ubyte', 3)
    test_y = load_idx(root / 't10k-labels-idx1-ubyte', 1)
    for x, y in ((train_x, train_y), (test_x, test_y)):
        if x.shape[1:] != (28, 28) or len(x) != len(y) or bool((y > 9).any()):
            raise ValueError('MNIST requires 28x28 images and matching labels in 0..9')
    return train_x, train_y, test_x, test_y
