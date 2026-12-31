"""Atomic, single-writer per-user execution-state persistence."""
from __future__ import annotations
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import tempfile
import torch

SCHEMA = 1


def detached(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to('cpu').clone()
    if isinstance(value, dict):
        return {k: detached(v) for k, v in value.items()}
    if isinstance(value, list):
        return [detached(v) for v in value]
    if isinstance(value, tuple):
        return tuple(detached(v) for v in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f'unsupported profile value: {type(value).__name__}')


class Profiles:
    def __init__(self, directory, model_hash, codec_hash):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model_hash, self.codec_hash = model_hash, codec_hash

    def _path(self, user):
        if not isinstance(user, str) or not user:
            raise ValueError('user ID must be a nonempty opaque string')
        return self.directory / (hashlib.sha256(user.encode()).hexdigest() + '.pt')

    @contextmanager
    def _lock(self):
        with (self.directory / '.lock').open('a+b') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def save(self, user, state):
        path = self._path(user)
        record = {'schema': SCHEMA, 'model_hash': self.model_hash, 'codec_hash': self.codec_hash,
                  'user_hash': path.stem, 'state': detached(state)}
        with self._lock():
            fd, name = tempfile.mkstemp(prefix='.profile-', dir=self.directory)
            try:
                with os.fdopen(fd, 'wb') as out:
                    torch.save(record, out)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(name, path)
                dirfd = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(dirfd)
                finally:
                    os.close(dirfd)
            finally:
                if os.path.exists(name):
                    os.unlink(name)

    def load(self, user, device='cpu'):
        path = self._path(user)
        with self._lock():
            if not path.exists():
                return None
            record = torch.load(path, map_location=device, weights_only=True)
        expected = (SCHEMA, self.model_hash, self.codec_hash, path.stem)
        actual = tuple(record.get(k) for k in ('schema', 'model_hash', 'codec_hash', 'user_hash'))
        if actual != expected:
            raise ValueError('profile schema, model, codec, or user mismatch')
        return record['state']

    def delete(self, user):
        with self._lock():
            self._path(user).unlink(missing_ok=True)
