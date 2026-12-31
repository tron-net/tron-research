"""Frozen r11e checkpoints. All likelihoods score the same gold target bytes."""
from hashlib import sha256
from itertools import islice
from math import log
from pathlib import Path
import random
import re
import sysconfig
from time import monotonic

import torch
from torch.nn import functional as F

from mind.model import Transformer
from slate.data import documents


@torch.inference_mode()
def bits(model, prefix, targets, batch=16, tick=None):
    """Exact rolling likelihood. Prefix includes the input predicting targets[0]."""
    if not prefix or not targets:
        raise ValueError("Need a nonempty prefix and targets")
    device = model.embedding.weight.device
    w = model.cfg.context
    ids = torch.tensor(prefix + targets, device=device)
    start = len(prefix)-1
    losses = []

    def add(scores, offset):
        gold = ids[offset+1:offset+len(scores)+1]
        losses.append(F.cross_entropy(scores.float(), gold, reduction='none'))

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        if isinstance(model, Transformer):
            # The first w predictions use positions 0..w-1. Thereafter every
            # prediction uses position w-1 of a newly reindexed causal window.
            if start < w:
                logits, _ = model(ids[:-1][:w, None])
                add(logits[start:, 0], start)
            offset = max(start, w)
            if offset < len(ids)-1:
                windows = ids[offset-w+1:-1].unfold(0, w, 1)
                for group in windows.split(batch):
                    scores, _ = model(group.T.contiguous())
                    add(scores[-1], offset)
                    offset += len(group)
                    del scores
                    if tick:
                        tick(offset-start, len(targets))
        else:
            state = None
            for offset in range(0, len(ids)-1, w):
                logits, state = model(ids[:-1][offset:offset+w, None], state)
                first = max(start-offset, 0)
                if first < len(logits):
                    add(logits[first:, 0], offset+first)
    result = torch.cat(losses).double().cpu()/log(2)
    if len(result) != len(targets) or not result.isfinite().all():
        raise RuntimeError("Invalid rolling scores")
    return result


def byte_counts(codec, ids):
    # ByteLevel uses one reversible Unicode symbol per byte. Decoding partial
    # UTF-8 words at a bin boundary would count replacement characters.
    if codec.bpe is None:
        return torch.ones(len(ids), dtype=torch.long)
    return torch.tensor([len(codec.bpe.id_to_token(i)) for i in ids])


def corpora(toy):
    if toy:
        yield "web", "A short letter about coffee. "*40
        yield "python", "def example(x): return 5*x\n"*50
        return
    held = list(islice(documents("fineweb"), 32))
    yield "web", b'\n'.join(held).decode()
    # A reproducible domain shift with previously unseen identifier strings.
    rng = random.Random(11)
    names = {}
    def alias(match):
        key = match.group()
        if key not in names:
            names[key] = "var_" + ''.join(rng.choices('abcdefghijklmnopqrstuvwxyz', k=6))
        return names[key]
    root = Path(sysconfig.get_path('stdlib'))
    source = '\n'.join((root/f'{name}.py').read_text(encoding='utf8')
                       for name in ('ast', 'inspect', 'argparse'))
    yield "python", re.sub(r'\b[a-zA-Z_]\w{4,}\b', alias, source)


def noisy_prefix(codec, prefix, rng):
    text = list(codec.decode(prefix))
    # Only swap internal ASCII letters. Keep UTF-8 and the scored suffix intact.
    for i in range(1, len(text), 2):
        pair = ''.join(text[i-1:i+1])
        if pair.isascii() and pair.isalpha() and rng.random() < .2:
            text[i-1], text[i] = text[i], text[i-1]
    return codec.encode(''.join(text))


def measure(model, codec, ids, distractors, progress):
    w = model.cfg.context
    boundary = [codec.end]
    sizes = byte_counts(codec, ids)
    first = bits(model, boundary, ids, tick=progress)
    stats = {}

    def record(name, values, counts):
        stats[name] = dict(bpb=float(values.sum()/counts.sum()), tokens=len(values),
                           bytes=int(counts.sum()))

    record("first", first, sizes)
    pos = 0
    while pos < len(ids):
        stop = min(max(w, 2*pos), len(ids))
        record(f"positions {pos}–{stop-1}", first[pos:stop], sizes[pos:stop])
        pos = stop

    # A separator precedes both passes. Beyond w tokens the control sees
    # identical windows, so reuse their first-pass scores exactly.
    control = isinstance(model, Transformer)
    n = w if control else len(ids)
    second = torch.cat((bits(model, boundary+ids+boundary, ids[:n]), first[n:]))
    record("second", second, sizes)
    record("repeat gain", first-second, sizes)
    record("repeat gain after window", first[w:]-second[w:], sizes[w:])
    unrelated = bits(model, boundary+distractors+boundary, ids[:w])
    record("repeat vs unrelated gain", unrelated-second[:w], sizes[:w])

    # Four contiguous sessions. Reset at each join, then contrast predictions
    # immediately and after both arms have read one full window of common text.
    joins = [len(ids)*i//4 for i in range(1, 4)]
    carry, remote, normal, typo, junk = [], [], [], [], []
    rng = random.Random(11)
    span = w//4
    for j in joins:
        fresh = bits(model, boundary, ids[j:j+w] if control else ids[j:j+2*w])
        carry.append(fresh[:w]-first[j:j+w])
        distant = first[j+w:j+2*w]
        remote.append(torch.zeros_like(distant) if control else fresh[w:]-distant)
        # A slice can cut a UTF-8 sequence. Give both clean and noisy
        # prefixes the same decode/encode boundary handling.
        prefix = codec.encode(codec.decode(ids[j-w//2:j]))
        target = ids[j:j+span]
        normal.append(bits(model, boundary+prefix, target))
        typo.append(bits(model, boundary+noisy_prefix(codec, prefix, rng), target))
        junk.append(bits(model, boundary+prefix+distractors[j:j+w//2], target))

    def counts(offset, length):
        return torch.cat([sizes[j+offset:j+offset+length] for j in joins])
    record("carry gain", torch.cat(carry), counts(0, w))
    record("remote gain", torch.cat(remote), counts(w, w))
    for name, values in (("clean", normal), ("typo", typo), ("distractor", junk)):
        record(name, torch.cat(values), counts(0, span))
        if name != "clean":
            record(name+" penalty", torch.cat(values)-torch.cat(normal), counts(0, span))
    return stats


def run(ctx):
    tron, control, codec = ctx.pair('web')
    w = control.cfg.context
    streams = {name: codec.encode(text)[:32*w] for name, text in corpora(ctx.toy)}
    data = dict(seed=11, window=w, checkpoint='web', streams={})
    rows = []
    notes = {
        "repeat gain": "first minus second read",
        "repeat gain after window": "same recent window, entire remaining stream",
        "repeat vs unrelated gain": "other domain minus repeat, first window",
        "carry gain": "reset minus continuous, first window of sessions 2–4",
        "remote gain": "reset minus continuous, second window of sessions 2–4",
        "typo penalty": "transposed letters minus clean prefix",
        "distractor penalty": "other-domain insertion minus clean prefix",
    }
    for name, ids in streams.items():
        if len(ids) < 8*w:
            raise RuntimeError(f"Short held {name} stream ({len(ids)} tokens)")
        other = streams["python" if name == "web" else "web"]
        noise = (other * (1+len(ids)//len(other)))[:len(ids)]
        details = data['streams'][name] = dict(tokens=len(ids),
            sha256=sha256(torch.tensor(ids, dtype=torch.int32).numpy().tobytes()).hexdigest())
        def progress(done, total):
            nonlocal last
            if done == total or monotonic()-last >= 20 or done == w+16:
                if ctx.device == 'cuda':
                    torch.cuda.synchronize()
                ctx.progress(name+' rolling windows', done, total, start)
                last = monotonic()
        for key, model in (('tron', tron), ('transformer', control)):
            start = last = monotonic()
            details[key] = measure(model, codec, ids, noise, progress)
        for metric, result in details['tron'].items():
            note = notes.get(metric, "frozen web weights")
            rows.append(dict(probe=f"{name} {metric} BPB", tron=result['bpb'],
                             transformer=details['transformer'][metric]['bpb'],
                             higher=metric.endswith("gain") or metric=="repeat gain after window",
                             notes=f"{note}, {result['tokens']} targets"))
        ctx.emit("context", rows, data)
