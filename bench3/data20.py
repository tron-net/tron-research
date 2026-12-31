"""Local, deterministic Round 20 data primitives; never truncate records."""
from __future__ import annotations
from collections import deque
from itertools import chain
import hashlib
import random
import torch
from mindbench.streams import turns


def split_web(records, count=32):
    """Reserve the first distinct documents and exclude matching later records."""
    iterator = iter(records)
    held, seen = [], set()
    for raw in iterator:
        raw = raw.encode('utf-8') if isinstance(raw, str) else bytes(raw)
        digest = hashlib.sha256(raw).digest()
        if digest not in seen:
            held.append(raw); seen.add(digest)
        if len(held) == count:
            break
    if len(held) != count:
        raise ValueError('insufficient distinct held-out web documents')
    def remaining():
        for raw in iterator:
            raw = raw.encode('utf-8') if isinstance(raw, str) else bytes(raw)
            if hashlib.sha256(raw).digest() not in seen:
                yield raw
    return held, remaining()


def split_chat(conversations, count=256):
    iterator = iter(conversations)
    held = []
    for _ in range(count):
        try:
            held.append(next(iterator))
        except StopIteration as exc:
            raise ValueError('insufficient held-out conversations') from exc
    blocked = {pair for dialog in held for pair in turns(dialog)}
    def remaining():
        for dialog in iterator:
            if blocked.isdisjoint(turns(dialog)):
                yield dialog
    return held, remaining()


def shuffle_buffer(records, seed, size=4096):
    if size < 1:
        raise ValueError('shuffle buffer must be positive')
    rng = random.Random(seed)
    it = iter(records)
    buf = []
    for item in it:
        if len(buf) < size:
            buf.append(item)
            continue
        i = rng.randrange(len(buf))
        yield buf[i]
        buf[i] = item
    rng.shuffle(buf)
    yield from buf


def web_windows(codec, documents, length):
    """One-token overlap retains each target at adjacent window boundaries."""
    if length <= 0:
        raise ValueError('length must be positive')
    pending = deque([codec.end])
    for document in documents:
        text = document.decode('utf-8') if isinstance(document, bytes) else document
        pending.extend(codec.encode(text)); pending.append(codec.end)
        while len(pending) > length:
            seq = [pending.popleft() for _ in range(length)]
            seq.append(pending[0])
            yield torch.tensor(seq[:-1]), torch.tensor(seq[1:])


def pack_chat(codec, pairs, length, counters):
    """Pack complete exchanges; labels mask prompts, separators and padding."""
    ids, labels = [], []
    for prompt, reply in pairs:
        p, a = codec.prompt(prompt), codec.reply(reply)
        seq = p + a
        lab = [-100]*len(p) + a[:-1] + [-100]
        if len(seq) > length+1:
            counters['dropped'] = counters.get('dropped', 0)+1
            continue
        if ids and len(ids)+len(seq)>length+1:
            pad = length+1-len(ids)
            yield torch.tensor((ids+[codec.end]*pad)[:-1]), torch.tensor((labels+[-100]*pad)[1:])
            ids, labels = [], []
        ids.extend(seq); labels.extend(lab)
        counters['accepted'] = counters.get('accepted', 0)+1
    if ids:
        pad=length+1-len(ids)
        yield torch.tensor((ids+[codec.end]*pad)[:-1]), torch.tensor((labels+[-100]*pad)[1:])
