"""Deterministic byte-rent training and unshuffled, reset-aware input."""

import heapq
import json
import math
from collections import Counter
from typing import NamedTuple

import torch


revision = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"


def frames(raw):
    for start in range(0, len(raw), 256):
        yield raw[start:start+256]


class ByteRent:
    def __init__(self, counts, rent):
        self.rent = rent
        self.counts = counts
        total = sum(counts.values()) + .5*len(counts)
        self.pieces = [bytes([i]) for i in range(256)] + [b""]*16
        self.pieces.extend(sorted(piece for piece in counts if len(piece) > 1))
        self.cost = [math.inf]*len(self.pieces)
        self.trie = {}
        for index, piece in enumerate(self.pieces):
            if not piece:
                continue
            node = self.trie
            for byte in piece:
                node = node.setdefault(byte, {})
            node[None] = index
            self.cost[index] = rent - math.log2((counts[piece]+.5)/total)

    def segment(self, raw, exclude=None):
        best = [0.] + [math.inf]*len(raw)
        final = [0]*len(best)
        for start in range(len(raw)):
            node = self.trie
            for end in range(start+1, len(raw)+1):
                node = node.get(raw[end-1])
                if node is None:
                    break
                token = node.get(None)
                if token is None or token == exclude:
                    continue
                price = best[start] + self.cost[token]
                if price < best[end]:  # earliest start wins equal-cost ties
                    best[end], final[end] = price, token
        ids = []
        pos = len(raw)
        while pos:
            ids.append(final[pos])
            pos -= len(self.pieces[final[pos]])
        return ids[::-1], best[-1]

    def encode(self, raw):
        return [token for frame in frames(raw) for token in self.segment(frame)[0]]

    def decode(self, ids):
        return b"".join(self.pieces[token] for token in ids)

    @classmethod
    def fit(cls, samples, vocab, rent=1.):
        sample = [frame for raw in samples for frame in frames(raw)]
        counts = Counter(frame[i:i+n] for frame in sample for n in range(2, 25)
                         for i in range(len(frame)-n+1))
        target = vocab - 272
        if not 0 <= target <= len(counts):
            raise ValueError("insufficient distinct pieces; increase sample bytes or reduce vocabulary")
        candidates = heapq.nsmallest(2*target, counts, key=lambda p: (-counts[p]*(len(p)-1), p))
        singles = Counter(byte for frame in sample for byte in frame)
        initial = {bytes([i]): singles[i] for i in range(256)}
        initial.update({p: counts[p] for p in candidates})
        del counts
        codec = cls(initial, rent)
        finalRounds = 0
        while finalRounds < 2:
            used = Counter(token for frame in sample for token in codec.encode(frame))
            fitted = {p: used[i] for i, p in enumerate(codec.pieces) if p}
            excess = len(codec.pieces) - vocab
            if excess:
                penalties = []
                for i in range(272, len(codec.pieces)):
                    piece = codec.pieces[i]
                    penalty = used[i]*(codec.segment(piece, i)[1]-codec.cost[i]) if used[i] else 0.
                    penalties.append((penalty, piece))
                drop = min(excess, math.ceil(.2*len(penalties)))
                for _, piece in sorted(penalties)[:drop]:
                    del fitted[piece]
            else:
                finalRounds += 1
            codec = cls(fitted, rent)
        return codec

    def save(self, path):
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(rent=self.rent, counts={p.hex(): n for p, n in self.counts.items()})))
        temp.replace(path)

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        return cls({bytes.fromhex(p): n for p, n in data["counts"].items()}, data["rent"])


def documents(source):
    while True:
        if source == "synthetic":
            yield b"Rain falls on the lake. A fox visits the lake.\n"*4
            yield "A map, a key, a map. नदी\n".encode()*5
        elif source == "fineweb":
            from datasets import load_dataset
            stream = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train",
                                  revision=revision, streaming=True)
            for row in stream:
                if row["text"]:
                    yield row["text"].encode()
        else:
            with open(source, "rb") as handle:
                found = False
                for line in handle:
                    found = True
                    yield line
                if not found:
                    raise ValueError("empty local corpus")


def sampleBytes(source, size):
    for doc in documents(source):
        yield doc[:size]
        size -= min(len(doc), size)
        if not size:
            return


def tiles(stream, codec, length):
    """One BOS per document; all scored targets carry bytes, no cross-doc labels."""
    for raw in stream:
        buffer = [256]
        first = True
        for frame in frames(raw):
            buffer.extend(codec.encode(frame))
            while len(buffer) > length:
                ids = buffer[:length+1]
                yield ids, first, len(codec.decode(ids[1:]))
                buffer = buffer[length:]
                first = False
        if len(buffer) > 1:
            yield buffer, first, len(codec.decode(buffer[1:]))


def packs(stream, codec, length):
    """Greedy whole-document packs. Never score a separator or part of a rejected record."""
    targets, lengths, count = [], [], 0
    dropped = 0
    for raw in stream:
        tokens = []
        for frame in frames(raw):
            tokens.extend(codec.encode(frame))
            if len(tokens) > length:
                break
        if not 0 < len(tokens) <= length:
            dropped += 1
            if dropped == 1024:
                raise ValueError("no records fit in 1024 attempts; increase --tile")
            continue
        dropped = 0
        if len(targets)+len(tokens) > length:
            yield targets, lengths, count
            targets, lengths, count = [], [], 0
        targets.extend(tokens)
        lengths.append(len(tokens))
        count += len(raw)
    if targets:
        yield targets, lengths, count


class Layout(NamedTuple):
    doc: torch.Tensor
    pos: torch.Tensor
    ends: torch.Tensor


def unpack(batch, stride, device):
    targets, lengths, _ = batch
    inputs, ends = [], []
    for length in lengths:
        offset = len(inputs)
        inputs.append(256)
        inputs.extend(targets[offset:offset+length-1])
        ends.extend(range(offset+stride-1, offset+length, stride))
    # One transfer; derive the reset mask from reserved BOS, never content.
    data = torch.tensor(inputs+targets+ends, dtype=torch.long, device=device)
    ids, labels, endpoints = data.split((len(inputs), len(targets), len(ends)))
    reset = ids == 256
    times = torch.arange(len(ids), device=device)
    pos = times - torch.cummax(times*reset, 0).values
    return ids, labels, Layout(reset.long().cumsum(0)-1, pos, endpoints)
