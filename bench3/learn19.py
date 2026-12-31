"""Stage 0. Only the two color targets enter the objective."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WORDS = "_ follow a instead of b keep today ignore and".split()
# Action order is follow A/B, copy A/B.
def instruction(action, split, variant=0):
    x, y = "ab"[action % 2], "ba"[action % 2]
    verb = f"follow {x}" if action < 2 else f"keep {x} today"
    if split == "train":
        return f"ignore {y} and {verb}" if variant else f"{verb} instead of {y}"
    if split == "dev":
        return f"{verb} ignore {y}"
    if split == "test":
        return f"instead of {y} {verb}"
    raise ValueError(split)


TEXTS = [instruction(a, s, v) for s in ("train", "dev", "test")
         for v in range(1 + (s == "train")) for a in range(4)]


def encode(texts, device="cpu"):
    rows = [[WORDS.index(w) for w in t.split()] for t in texts]
    if any(not 0 < len(r) <= 6 for r in rows):
        raise ValueError("invalid record length")
    return torch.tensor([r + [0]*(6-len(r)) for r in rows], device=device)


class Controller(nn.Module):
    def __init__(self, transformer=False):
        super().__init__()
        d = 30 if transformer else 32
        self.emb = nn.Embedding(len(WORDS), d, padding_idx=0)
        self.transformer = transformer
        if transformer:
            self.position = nn.Embedding(6, d)
            self.block = nn.TransformerEncoderLayer(d, 3, 37, dropout=0., batch_first=True)
        else:
            self.block = nn.GRU(d, d, batch_first=True)
        self.head = nn.Linear(d, 4)
        self.transitions = nn.Parameter(torch.zeros(2, 8, 8))

    def forward(self, ids):
        x = self.emb(ids)
        if self.transformer:
            x = self.block(x + self.position.weight, src_key_padding_mask=ids.eq(0))
        else:
            x = self.block(x)[0]
        last = x[torch.arange(len(ids), device=x.device), ids.ne(0).sum(1)-1]
        return self.head(last).float()

    def loss(self, ids, candidates, op, answers):
        weights = self(ids).softmax(-1)
        matrices = self.transitions.softmax(-1)[op]
        with torch.autocast(ids.device.type, enabled=False):
            inputs = (weights[:, None, :, None] * candidates).sum(2)
            output = inputs @ matrices
            return F.nll_loss(output.clamp_min(1e-30).log().reshape(-1, 8), answers.flatten())

    @torch.no_grad()
    def freeze(self):
        self.eval().requires_grad_(False)
        actions = self(encode(TEXTS, self.transitions.device)).argmax(-1).tolist()
        return dict(zip(TEXTS, actions)), self.transitions.argmax(-1).tolist()


def batch(rng, tokens, n=128):
    # Eight randomly permuted source colors, sampled at two distinct addresses.
    sources = rng.permuted(np.tile(np.arange(8), (n, 1)), axis=1)
    a = rng.integers(8, size=n)
    b = (a + rng.integers(1, 8, size=n)) % 8
    old = sources[np.arange(n)[:, None], np.stack([a, b], 1)]
    new = (old + rng.integers(1, 8, size=(n, 1))) % 8
    probes = np.stack([np.tile(old, (1, 2)), np.concatenate([new, old], 1)], 1)
    action, variant, op = rng.integers([4, 2, 2], size=(n, 3)).T
    gold = (probes[np.arange(n), :, action] + op[:, None]) % 8
    ids, x, bits, answers = [torch.as_tensor(v, device=tokens.device) for v in
                            (action + 4*variant, probes, op, gold)]
    return tokens[ids], (x[..., None] == torch.arange(8, device=x.device)).float(), bits, answers


def sizes():
    result = {}
    for name, attention in (("tron", False), ("transformer", True)):
        d = 30 if attention else 32
        per_word = 4*d*d + 2*d*37 + 2*6*d if attention else 6*d*d
        result[name] = dict(parameters=sum(p.numel() for p in Controller(attention).parameters()),
                            train_matrix_flops_per_example=6*(6*per_word + 4*d + 2*64))
    return result
