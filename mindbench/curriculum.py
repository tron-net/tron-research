"""Round 12 training lanes and their lossless 512-position control view."""
import random
import torch

from .data import fresh, memory
from .streams import web_batches, chat_batches


def windows(pair, context):
    return tuple(x.T.reshape(-1, context).T.contiguous() for x in pair)


def drill(codec, noise, rng, length, progress, web):
    ids, labels = [], []
    gaps = [0, 4, 16, 64]
    if progress >= .15:
        gaps.extend([128, 256, 576])
    if progress >= .35:
        gaps.extend([768, 1088, 1100])
    # Reserve the first slot for the full distribution. Pack shorter
    # examples in the remaining space without cutting through any answer.
    while length+1-len(ids) >= 128:
        gap = rng.choice([g for g in gaps if g+128 <= length+1-len(ids)])
        # Establish an induction task before requiring paraphrase transfer.
        if web and progress < .25 and rng.random() < .8*(1-progress/.25):
            cue = rng.choice(('Name:', 'City:', 'Word:', 'Label:'))
            value = fresh(rng, False)
            start = rng.randrange(len(noise)-gap)
            prompt = (codec.encode(cue+' '+value+'.\n') + noise[start:start+gap]
                      + codec.encode(cue))
            reply = codec.reply(value)
        else:
            prompt, reply = memory(codec, rng, noise, gap)
        if len(prompt)+len(reply) > gap+128:
            raise ValueError('drill exceeded packing allowance')
        ids.extend(prompt+reply)
        labels.extend((prompt if web else [-100]*len(prompt))+reply)
    pad = length+1-len(ids)
    return torch.tensor((ids+[codec.end]*pad, labels+[-100]*pad), dtype=torch.int32)


def batches(stage, codec, source, noise, context, batch, steps):
    length = 3*context
    web = stage == 'web'
    rng = random.Random(12 if web else 13)
    base = (web_batches(codec, source, length, batch) if web else
            chat_batches(codec, source, noise, context, 3*batch, 11))
    for step in range(steps):
        x, y = (v.clone() for v in windows(next(base), length))
        # One dedicated lane every other web batch and every chat batch.
        if not web or step % 2 == 0:
            # Take fresh distractors from the displaced lane during web training.
            distractors = x[:, 0].tolist() if web else noise
            seq, label = drill(codec, distractors, rng, length, step/steps, web)
            x[:, 0], y[:, 0] = seq[:-1], label[1:]
        yield x, y
