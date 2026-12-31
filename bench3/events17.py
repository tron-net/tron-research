"""Paired one-shot streams and independent final queries."""

import numpy as np

from .events16 import phrase, tensor


def split(vocab, test):
    keys = np.arange(vocab)
    return keys[(keys + keys // 16 + keys // 256) % 2 == int(test)]


def encode(r, vocab, k, t, y, query=False):
    data = phrase(r, k % 256, t, y, query)
    if vocab == 256:
        return data
    return np.concatenate((data, (k // 256)[..., None]), -1)


def batch(r, vocab, b, n, q, device):
    """Insert q distinct targets among unrelated events, with occasional revisions."""
    pool = split(vocab, False)
    # Draw without replacement within each lane. Noise never overwrites a target.
    order = r.permuted(np.broadcast_to(pool, (b, len(pool))), axis=1)
    lanes = np.arange(b)[:, None]
    keys = order[lanes, r.integers(q, len(pool), (b, n))]
    kinds = r.integers(3, size=keys.shape)
    labels = r.integers(8, size=keys.shape)
    k = order[:, :q]
    t = r.integers(3, size=k.shape)
    y = r.integers(8, size=k.shape)
    pos = r.permuted(np.broadcast_to(np.arange(n), (b, n)), axis=1)[:, :q].copy()
    if q > 1:
        # Guarantee coverage of the longest gap even on a single long stream.
        pos[0, pos[0].argmin()] = 0
    change = (r.random(k.shape) < 0.4) & (pos > 0)
    earlier = pos - 1
    for values, target in ((keys, k), (kinds, t)):
        values[lanes, pos] = target
        if n > 1:
            values[lanes, earlier] = np.where(change, target, values[lanes, earlier])
            values[lanes, pos] = target
    labels[lanes, pos] = y
    return tuple(
        tensor(a, device)
        for a in (
            encode(r, vocab, keys, kinds, labels),
            encode(r, vocab, k, t, y, True),
            y ^ (t == 2),
        )
    )


def stream(seed, vocab, b, gap, device, offset=0):
    r = np.random.default_rng(seed)
    k = r.choice(split(vocab, True), (b, 1))
    t = (np.arange(b)[:, None] + offset) % 3
    y = r.integers(8, size=k.shape)
    z = (y + r.integers(1, 8, size=k.shape)) % 8
    teach = encode(r, vocab, k, t, y)
    query = encode(r, vocab, k, t, y, True)
    correction = encode(r, vocab, k, t, z)
    shape = (b, gap)
    noise = encode(
        r,
        vocab,
        (k + r.integers(1, vocab, size=shape)) % vocab,
        r.integers(3, size=shape),
        r.integers(8, size=shape),
    )
    return tuple(
        tensor(a, device)
        for a in (teach, noise, query, correction, y ^ (t == 2), z ^ (t == 2))
    )


def capacity(seed, vocab, b, n, device):
    r = np.random.default_rng(seed)
    # At 256 facts the small vocabulary necessarily includes training names.
    pool = split(vocab, True) if n <= vocab // 2 else np.arange(vocab)
    k = np.stack([r.choice(pool, n, replace=False) for _ in range(b)])
    t = r.integers(3, size=k.shape)
    y = r.integers(8, size=k.shape)
    return tuple(
        tensor(a, device)
        for a in (
            encode(r, vocab, k, t, y),
            encode(r, vocab, k, t, y, True),
            y ^ (t == 2),
        )
    )
