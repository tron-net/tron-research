"""WP-07 synthetic stream contract.

Every task uses the same vocabulary of 32 symbols.  A fresh independent
``numpy.random.default_rng`` stream is created for each task/length/seed.
Labels are generated from the tape only; no model is consulted here.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from mindbench import algorithm12

TASKS = ("latch", "noisy_latch", "recall", "revision", "untouched")
_OFFSET = {name: i for i, name in enumerate(TASKS)}


def _rng(task: str, length: int, batch: int, seed: int) -> np.random.Generator:
    if task not in _OFFSET:
        raise ValueError(f"unknown task {task!r}")
    if length <= 0 or batch <= 0:
        raise ValueError("length and batch must be positive")
    # Explicit integer seed sequence makes task streams independent of Python's
    # process-randomized hash() and independent of each other.
    return np.random.default_rng([int(seed), int(length), int(batch), _OFFSET[task]])


def cases(task: str, length: int, batch: int, seed: int) -> tuple[Tensor, Tensor]:
    """Return CPU long ``[T,B]`` inputs and labels with a 32-symbol vocabulary.

    Unscored positions have label -100.  ``revision`` and ``untouched`` reuse
    the recall generator and insert a second binding at ticks 12 and 13.
    """
    rng = _rng(task, length, batch, seed)
    if task in ("latch", "noisy_latch"):
        x, y = algorithm12.examples(task, length, batch, rng)
    elif task == "recall":
        x, y = algorithm12.examples("recall", length, batch, rng)
    elif task in ("revision", "untouched"):
        if length < 15:
            raise ValueError("revision/untouched need length >= 15")
        x, y = algorithm12.examples("recall", length, batch, rng)
        x = np.asarray(x).copy()
        y = np.asarray(y).copy()
        lanes = np.arange(batch)
        keys = x[:8:2]                 # [4,B], distinct symbols
        values = x[1:8:2]              # [4,B]
        query_key = x[-1]
        query = (keys == query_key).argmax(axis=0)
        old = values[query, lanes]
        new = (old + 1 + rng.integers(7, size=batch)) % 8
        if task == "revision":
            x[12] = query_key
            x[13] = new
            y[-1] = new
        else:
            other = (query + 1 + rng.integers(3, size=batch)) % 4
            other_key = keys[other, lanes]
            other_old = values[other, lanes]
            candidates = np.arange(8, dtype=np.int64)
            allowed = ((candidates[None, :] != other_old[:, None]) &
                       (candidates[None, :] != y[-1][:, None]))
            other_new = candidates[allowed.argmax(axis=1)]
            x[12] = other_key
            x[13] = other_new
            # x[-1] and y[-1] are deliberately left unchanged.
    else:
        raise ValueError(f"unknown task {task!r}")
    x = torch.as_tensor(np.asarray(x), dtype=torch.long).cpu().contiguous()
    y = torch.as_tensor(np.asarray(y), dtype=torch.long).cpu().contiguous()
    if x.shape != (length, batch) or y.shape != (length, batch):
        raise RuntimeError("task generator returned wrong shape")
    if x.min() < 0 or x.max() >= 32:
        raise RuntimeError("task input outside 32-symbol vocabulary")
    return x, y
