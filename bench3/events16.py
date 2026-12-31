"""Seeded noisy phrases. Split composite names by parity of their two parts."""

import numpy as np
import torch

TRAIN, TEST = [
    np.array([i for i in range(256) if (i // 16 + i) % 2 == p]) for p in range(2)
]
TASKS = ("map", "preference", "conditional")
SHOTS = (1, 2, 4, 8)


def phrase(r, key, kind, label, query=False):
    key, kind, label = np.broadcast_arrays(key, kind, label)
    draw = lambda n: r.integers(n, size=key.shape)
    side = (kind == 1) * draw(2)
    other = (label + 1 + draw(7)) % 8
    left, right = np.where(side, other, label), np.where(side, label, other)
    if query:
        left, right = draw(8), draw(8)
    data = np.stack(
        [
            16 + kind,
            key // 16,
            key % 16,
            left,
            right,
            side,
            (kind == 2) * int(query),
            draw(16),
        ],
        -1,
    )
    return np.where(draw(2)[..., None], np.roll(data, 1, -1), data)


def tensor(x, device):
    return torch.as_tensor(x, dtype=torch.long, device=device)


def train_batch(r, b, device):
    keys = r.choice(TRAIN, (b, 8))
    kinds = r.integers(3, size=keys.shape)
    labels = r.integers(8, size=keys.shape)
    lane = np.arange(b)
    last = r.integers(8, size=b)
    key, kind, y = [x[lane, last] for x in (keys, kinds, labels)]
    replacement = np.where(key == TRAIN[0], TRAIN[1], TRAIN[0])
    keys = np.where(keys == key[:, None], replacement[:, None], keys)
    keys[lane, last] = key
    earlier = (np.arange(8) < last[:, None]) & (r.random(keys.shape) < 0.32)
    keys[earlier] = np.broadcast_to(key[:, None], keys.shape)[earlier]
    kinds[earlier] = np.broadcast_to(kind[:, None], keys.shape)[earlier]
    same = earlier & (r.random(keys.shape) < 0.5)
    labels[same] = np.broadcast_to(y[:, None], keys.shape)[same]
    return tuple(
        tensor(x, device)
        for x in (
            phrase(r, keys, kinds, labels),
            phrase(r, key[:, None], kind[:, None], y[:, None], True),
            y ^ (kind == 2),
        )
    )


def stream(seed, reps, gap, device, mixed=False):
    r = np.random.default_rng(seed)
    kind = np.tile(np.repeat(np.arange(3), 4), reps)
    shots = np.tile(SHOTS, 3 * reps)
    b = len(kind)
    key = r.choice(TEST, b)
    y = r.integers(8, size=b)
    new = (y + 1 + r.integers(7, size=b)) % 8
    pool = r.choice(TRAIN, 32, replace=False)

    def distract(n):
        shape = (b, n)
        return phrase(
            r,
            r.choice(pool, shape),
            r.integers(3, size=shape),
            r.integers(8, size=shape),
        )

    teach = distract(8)
    for t in range(8):
        teach[:, t] = np.where(
            (shots >= 8 - t)[:, None], phrase(r, key, kind, y), teach[:, t]
        )
    noise = distract(gap)
    if mixed:
        # Keep every other token and the query identical across probes.
        other = (
            key[:, None]
            + np.random.default_rng(seed + 1000000).integers(1, 256, (b, gap))
        ) % 256
        offset = (noise[..., 0] < 16).astype(int)
        lanes, ticks = np.arange(b)[:, None], np.arange(gap)
        noise[lanes, ticks, offset + 1] = other // 16
        noise[lanes, ticks, offset + 2] = other % 16
    return tuple(
        tensor(x, device)
        for x in (
            teach,
            noise,
            phrase(r, key, kind, new)[:, None],
            phrase(r, key, kind, y, True)[:, None],
            y ^ (kind == 2),
            new ^ (kind == 2),
        )
    )


def capacity(seed, reps, device):
    r = np.random.default_rng(seed)
    keys = np.stack([r.permutation(TEST) for _ in range(reps)])
    kinds = r.integers(3, size=keys.shape)
    y = r.integers(8, size=keys.shape)
    return tuple(
        tensor(x, device)
        for x in (
            phrase(r, keys, kinds, y),
            phrase(r, keys, kinds, y, True),
            y ^ (kinds == 2),
        )
    )
