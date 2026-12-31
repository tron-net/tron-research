"""Held-out likelihood, exact greedy recall, and uncurated generations."""
import csv
import math
import random

import torch
from torch.nn import functional as F

from mind.chat import generate
from .data import memory, probes


@torch.inference_mode()
def bpb(model, codec, held):
    model.eval()
    inputs, labels = [], []
    count = 0
    for doc in held:
        text = doc[:8192].decode(errors='ignore')
        tokens = codec.encode(text)
        inputs.extend([codec.end] + tokens[:-1])
        labels.extend(tokens)
        count += len(text.encode())
    device = model.embedding.weight.device
    total = torch.zeros((), device=device)
    for x, y in zip(torch.tensor(inputs, device=device).split(model.cfg.context),
                    torch.tensor(labels, device=device).split(model.cfg.context)):
        scores, _ = model(x[:, None])
        total += F.cross_entropy(scores[:, 0].float(), y, reduction='sum')
    return dict(bytes=count, tokens=len(inputs), bpb=total.item()/math.log(2)/count)


@torch.inference_mode()
def recall(model, codec, noise, trials):
    model.eval()
    scores = {}
    for gap in (0, 64, model.cfg.context+64, 2*model.cfg.context+64):
        hits = 0
        for i in range(trials):
            prompt, target = memory(codec, random.Random(30000+i), noise, gap, held=True)
            # Exact match including end-of-turn is equivalent to all greedy
            # predictions on the gold prefix being correct. Never train here.
            device = model.embedding.weight.device
            source = torch.tensor(prompt, device=device)[:, None]
            state = None
            for part in source.split(model.cfg.context):
                logits, state = model(part, state)
            predictions = [logits[-1, 0].argmax()]
            for token in target[:-1]:
                logits, state = model(source.new_full((1, 1), token), state)
                predictions.append(logits[-1, 0].argmax())
            hits += int(torch.stack(predictions).tolist() == target)
        scores[gap] = dict(correct=hits, total=trials, accuracy=hits/trials)
    return scores


@torch.inference_mode()
def reply_metrics(model, held):
    model.eval()
    device = model.embedding.weight.device
    nll = torch.zeros((), device=device)
    tokens = byte_count = 0
    for prompt, reply, size in held:
        ids = torch.tensor(prompt+reply, device=device)
        scores, _ = model(ids[:-1, None])
        nll += F.cross_entropy(scores[len(prompt)-1:, 0].float(), ids[len(prompt):],
                               reduction='sum')
        tokens += len(reply)
        byte_count += size
    return dict(replies=len(held), tokens=tokens, bytes=byte_count,
                loss=nll.item()/tokens, bpb=nll.item()/math.log(2)/byte_count)


def transcripts(model, codec, limit):
    model.eval()
    rows = []
    for i, dialog in enumerate(probes(), 1):
        state = None
        for j, text in enumerate(dialog, 1):
            torch.manual_seed(100*i+j)
            reply, state = generate(model, codec, codec.prompt(text), state, limit)
            rows.append((i, j, text, reply))
    return rows


def write_samples(path, rows):
    with path.open('w', encoding='utf8', errors='backslashreplace') as raw:
        for i, j, text, reply in rows:
            if j == 1:
                print(f'--- {i} ---', file=raw)
            print('User: '+text+'\nTron:'+reply, file=raw)


def write_paired(path, tron_rows, control_rows):
    with path.open('w', encoding='utf8', newline='', errors='backslashreplace') as paired:
        writer = csv.writer(paired, delimiter='\t', lineterminator='\r\n')
        writer.writerow(('dialog', 'turn', 'User', 'tronChat', 'transformer'))
        for tron, control in zip(tron_rows, control_rows, strict=True):
            if tron[:3] != control[:3]:
                raise ValueError('Unpaired dialogue prompts')
            writer.writerow((*tron, control[-1]))


def read_samples(path):
    """Use the expected turn boundaries so multiline generated replies survive."""
    raw = path.read_bytes().decode('utf8')
    turns = [(i, j, text) for i, dialog in enumerate(probes(), 1)
             for j, text in enumerate(dialog, 1)]
    markers = [(f'--- {i} ---\n' if j == 1 else '') + f'User: {text}\nTron:'
               for i, j, text in turns]
    rows = []
    for index, (turn, marker) in enumerate(zip(turns, markers)):
        if not raw.startswith(marker) or not raw.endswith('\n'):
            raise ValueError('Saved TronChat prompts differ from the evaluation probes')
        raw = raw[len(marker):]
        end = raw.index('\n'+markers[index+1]) if index+1 < len(markers) else len(raw)-1
        rows.append((*turn, raw[:end]))
        raw = raw[end+1:]
    return rows
