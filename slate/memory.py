"""One mutable stream. Transactions read the old table and tile-local predecessors."""

import torch
from torch import nn
from torch.nn import functional as fn

from . import kernels


def sources(slots, times, queries, cutoffs):
    """Sorted writes and last matching producer strictly before each cutoff."""
    stride = len(queries) + 2
    order = (slots * stride + times).argsort()
    keys = slots[order] * stride + times[order]
    before = torch.searchsorted(keys, queries * stride + cutoffs) - 1
    source = order[before.clamp_min(0)]
    found = (before >= 0) & (slots[source] == queries)
    return order, source, found


def predecessor(table, slots, values, times, queries, cutoffs):
    """Read writes with time strictly below cutoff. Times unique per slot."""
    if not slots.numel():
        return table[queries]
    order, source, found = sources(slots, times, queries, cutoffs)
    mask = found.view(-1, *([1] * (values.ndim - 1)))
    result = torch.where(mask, values[source], table[queries])
    last = torch.ones_like(order, dtype=torch.bool)
    last[:-1] = slots[order[:-1]] != slots[order[1:]]
    final = order[last]
    table[slots[final]] = values[final].detach()
    return result


class Literal(nn.Module):
    """Three direct maps into a rolling token tape, with verified span continuation."""

    def __init__(self, config):
        super().__init__()
        self.slots = config.slots
        self.ringSize = config.ring
        self.fast = config.fastMemory
        generator = torch.Generator().manual_seed(371)
        self.register_buffer("hashes", torch.randint(config.slots, (3, 4, config.vocab),
                                                    generator=generator, dtype=torch.int32),
                             persistent=False)

    def addresses(self, windows):
        a, b, c, d = windows.unbind(1)
        h = self.hashes
        hashed = h[:, 0, a] ^ h[:, 1, b] ^ h[:, 2, c] ^ h[:, 3, d]
        return hashed.long() + self.slots * torch.arange(3, device=h.device)[:, None]

    @torch.no_grad()
    def forward(self, ids, state, layout=None):
        packed = layout is not None
        start = 0 if packed else state["position"]
        ring = None if packed else state["ring"]
        times = torch.arange(len(ids), device=ids.device)
        now = times + start

        def fetch(positions):
            if packed:
                return ids[positions.clamp(0, len(ids)-1)]
            old = ring[positions % self.ringSize].long()
            return torch.where(positions < start, old, ids[(positions - start).clamp(0, len(ids)-1)])

        prefix = fetch(start + torch.arange(-4, 0, device=ids.device))
        windows = torch.cat((prefix, ids)).unfold(0, 4, 1)
        addresses = self.addresses(windows)
        if packed:
            offset = layout.doc*(3*self.slots)
            writes = (addresses[:, :-1]+offset).masked_fill(layout.pos < 4, -1)
            _, source, found = sources(writes.flatten(), times.repeat(3),
                                       (addresses[:, 1:]+offset).flatten(), (times+1).repeat(3))
            pointers = (source % len(ids)).masked_fill(~found, -1).view(3, -1)
        else:
            skip = max(0, 4 - start)
            pointers = predecessor(
                state["banks"], addresses[:, skip:-1].flatten(), now[skip:].repeat(3),
                times[skip:].repeat(3), addresses[:, 1:].flatten(), (times+1).repeat(3)
            ).view(3, -1)
        offsets = torch.arange(-4, 0, device=ids.device)
        matches = (fetch(pointers[..., None] + offsets) == windows[1:]).all(-1)
        valid = (pointers >= 4) & (now - pointers <= self.ringSize - 5) & matches
        anchors = pointers.masked_fill(~valid, -1).amax(0)

        # A prior hit licenses at most 15 more predictions, only while all
        # intervening emitted IDs agree. Direct hits take priority (edits).
        previous = ids.new_full((15,), -1) if packed else state["anchors"]
        history = torch.cat((previous, anchors))
        if self.fast and kernels.available(ids):
            prediction = kernels.spans(history, ids if packed else ring, ids, start,
                                       self.ringSize, layout.pos if packed else None)
        elif self.fast and not ids.is_cuda and history.max() < 4:
            prediction = torch.full_like(ids, -1)
        else:
            age = torch.arange(16, device=ids.device)
            candidates = history.unfold(0, 16, 1).flip(1)
            index = candidates + age
            relative = torch.arange(15, device=ids.device)
            source = candidates[..., None] + relative
            seen = now[:, None, None] - age[None, :, None] + 1 + relative
            same = ((relative >= age[:, None]) | (fetch(source) == fetch(seen))).all(-1)
            usable = (candidates >= 4) & same & (now[:, None]-candidates < self.ringSize)
            if packed:
                usable = usable & (age <= layout.pos[:, None])
            choice = usable.int().argmax(1)
            prediction = fetch(index[times, choice]).masked_fill(~usable.any(1), -1)
        if packed:
            return prediction
        state["anchors"] = history[-15:].clone()
        ring[now[-self.ringSize:] % self.ringSize] = ids[-self.ringSize:].short()
        state["position"] += len(ids)
        return prediction


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def balance(logits):
    count = logits.size(-1)
    freq = fn.one_hot(logits.argmax(-1), count).float().mean(0)
    return count * (freq * logits.softmax(-1).mean(0)).sum(-1).mean()


class Semantic(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.query = nn.Parameter(torch.randn(2*config.codes, config.width) / config.width**.5)
        self.key = nn.Parameter(self.query.detach().clone())
        self.payload = nn.Parameter(torch.randn(config.value, config.width) / config.width**.5)

    def forward(self, x, trace, ids, state, components=None, layout=None):
        cfg = self.config
        packed = layout is not None
        p = rms(x)
        times = torch.arange(len(x), device=x.device)
        first = cfg.stride - (0 if packed else state["phase"]) - 1
        ends = layout.ends if packed else times[first::cfg.stride]
        query = fn.linear(p, self.query).float().view(-1, 2, cfg.codes)
        scores, codes = query.max(-1)
        reads = codes[:, 0]*cfg.codes + codes[:, 1]
        contribution = p + trace
        partial = None if packed else state["partial"]
        losses = dict(queryBalance=balance(query)*.01)
        if len(ends):
            if packed:
                offsets = torch.arange(1-cfg.stride, 1, device=x.device)
                sums = contribution[ends[:, None]+offsets].sum(1)
            else:
                initial = (partial + contribution[:first+1].sum(0))[None]
                rest = contribution[first+1:first+1+(len(ends)-1)*cfg.stride]
                sums = torch.cat((initial, rest.view(-1, cfg.stride, cfg.width).sum(1)))
                partial = contribution[first+1+(len(ends)-1)*cfg.stride:].sum(0)
            summary = rms(sums / cfg.stride)
            # Endpoint as cue; contextual mean plus fast trace as content.
            keys = fn.linear(p[ends], self.key).float().view(-1, 2, cfg.codes)
            winners = keys.argmax(-1)
            slots = winners[:, 0]*cfg.codes + winners[:, 1]
            payload = fn.linear(summary, self.payload).float().tanh()
            record = torch.cat((payload, p[ends, :32]), -1).half()
            if packed:
                offset = layout.doc*cfg.codes**2
                _, source, valid = sources(slots+offset[ends], ends, reads+offset, times)
                values = torch.where(valid[:, None], record[source], 0.)
                ids = ids + layout.doc*cfg.vocab
            else:
                values = predecessor(state["values"], slots, record, ends, reads, times)
                valid = predecessor(state["valid"], slots, torch.ones_like(slots, dtype=torch.bool),
                                    ends, reads, times)
            # Weak supervision only: next occurrence of this cue in the tile.
            # Singleton cues bootstrap with their own query. Never used in reads.
            order = ids.argsort(stable=True)
            later = order.roll(-1)
            linked = (ids[later] == ids[order]) & (later > order)
            paired = torch.where(linked, later, order)[order.argsort()[ends]]
            align = (fn.cross_entropy(query[paired].flatten(0, 1), winners.flatten())
                     + fn.cross_entropy(keys.flatten(0, 1), codes[paired].flatten())) / 2
            replay = fn.linear(record[:, :cfg.value].float(), self.payload.T).float()
            losses.update(alignment=align, keyBalance=.01*balance(keys),
                          reconstruction=.1*fn.mse_loss(replay, summary.detach()))
        elif packed:
            valid = torch.zeros_like(times, dtype=torch.bool)
            values = x.new_zeros(len(x), cfg.value+32)
        else:
            partial = partial + contribution.sum(0)
            values, valid = state["values"][reads], state["valid"][reads]
        if not packed:
            state["phase"] = (state["phase"] + len(x)) % cfg.stride
            state["partial"] = partial.detach()
        payload, tag = values.float().split((cfg.value, 32), -1)
        similarity = fn.cosine_similarity(p[:, :32], tag, dim=-1)
        trust = ((similarity - .35)/.4).clamp(0, 1) * valid
        gain = scores.sigmoid().prod(-1) * trust
        decoded = fn.linear(payload, self.payload.T).float()
        output = x + decoded * gain[:, None] / cfg.layers**.5
        if components is not None:
            components.update({key: cfg.semanticWeight*value for key, value in losses.items()})
        return output, sum(losses.values()), valid.float().mean(), (trust > 0).float().mean()
