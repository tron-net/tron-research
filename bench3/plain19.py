"""Additional unrestricted-history baseline. Direct color logits, no graph."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .learn19 import WORDS

# Each position sums a symbol and role-specific endpoint IDs. Zero is padding.
SOURCE, QUERY, UNIT, A, B = (21 + 64*i for i in range(5))
COLOR, BIT, ASK = 10, 18, 20


class Plain(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(21+5*64, 12, padding_idx=0)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(12, 3, 28, dropout=0., batch_first=True)
            for _ in range(2)])
        self.head = nn.Linear(12, 8)
        phase = torch.arange(512)[:, None] / 10000**(torch.arange(6)/6)
        self.register_buffer("pos", torch.cat([phase.sin(), phase.cos()], 1))

    def forward(self, records, probes, parallel=False):
        n = records.shape[1]
        if n > len(self.pos):
            raise ValueError("timeline exceeds position budget")
        x = self.embed(records).sum(2)/math.sqrt(2) + self.pos[:n]
        mask = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
        if parallel:
            # Simultaneous probes see the identical history and only their own query.
            mask[probes[0]:, probes[0]:] |= mask[probes[0]:, probes[0]:].T.clone()
            x[:, probes[0]:] = x[:, probes[0]:] - self.pos[probes[0]:n] + self.pos[probes[0]]
        for block in self.blocks:
            x = block(x, src_mask=mask, src_key_padding_mask=records[:, :, 0].eq(0))
        return self.head(x[:, probes]).float()

    def probes(self, ids, candidates, op, endpoints):
        n = len(ids)
        records = ids.new_zeros(n, 12, 5)
        unit, a, b, swap = endpoints.T
        records[:, 2:8, 0] = ids
        records[:, 2:8, 1:] = torch.stack([unit+UNIT, a+A, b+B, op+BIT], 1)[:, None]
        records[:, [8,11], 0] = ASK
        records[:, [8,11], 1] = unit[:, None]+QUERY
        order = torch.stack([swap, 1-swap], 1)
        values = candidates[:, :, :2].argmax(-1).gather(2, order[:, None].expand(-1,2,-1))
        records[:, [0,1,9,10], 0] = values.flatten(1)+COLOR
        records[:, [0,1,9,10], 1] = torch.stack([a,b], 1).gather(1, order).repeat(1,2)+SOURCE
        return self(records, [8,11])

    def loss(self, ids, candidates, op, answers, endpoints):
        logits = self.probes(ids, candidates, op, endpoints)
        return F.cross_entropy(logits.flatten(0,1), answers.flatten())


def endpoints(seed, step, n, device):
    rng = np.random.default_rng([seed, step, 1919])
    ids = rng.permuted(np.tile(np.arange(64), (n,1)), axis=1)[:, :3]
    return torch.as_tensor(np.column_stack([ids, rng.integers(2, size=n)]), device=device)


def timeline(ep, split):
    history, snapshots = [], []
    for phase in ep.phases:
        for e in phase:
            if e.a < 0:
                history.append([COLOR+e.value, SOURCE+e.node, 0, 0, 0])
            else:
                words = e.text(split).split()
                if len(words) > 6:
                    raise ValueError("oversized command")
                history.extend([[WORDS.index(w), UNIT+e.node, A+e.a, B+e.b, BIT+ep.ops[e.node]]
                                for w in words])
                history.extend([[0]*5]*(6-len(words)))
        snapshots.append(history + [[ASK, QUERY+i, 0, 0, 0] for i in ep.leaves])
    return snapshots


@torch.inference_mode()
def predict(model, episodes, split):
    device = model.pos.device
    results = []
    for start in range(0, len(episodes), 16):
        group = episodes[start:start+16]
        size = len(group[0].leaves)
        histories = [timeline(ep, split) for ep in group]
        phases = []
        for records in zip(*histories):
            n = len(records[0])
            x = torch.tensor(records, device=device)
            phases.append(model(x, list(range(n-size, n)), True).argmax(-1).cpu().numpy())
        results.extend(np.stack(phases, 1).tolist())
    return results, (n-size)*5*8
