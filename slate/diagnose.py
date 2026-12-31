"""Offline LM calibration and component audit. No external data or checkpoints."""

import json
import math
import random
from dataclasses import replace

import torch
from torch.nn import functional as fn

from .data import ByteRent
from .model import Slate, sizes


def report(label, step, ids, scores, loss, aux, stats):
    row = {key: round(float(value.detach()), 7) for key, value in stats.items()
           if not value.ndim}
    row.update(case=label, step=step, lm=loss.item(), aux=aux.item(),
               selfProbability=scores.detach().gather(1, ids[:-1, None]).exp().mean().item())
    print(json.dumps(row, allow_nan=False), flush=True)


@torch.no_grad()
def initial(cfg, label):
    torch.manual_seed(17)
    model = Slate(cfg)
    ids = torch.randint(cfg.vocab, (65,), generator=torch.Generator().manual_seed(71))
    scores, _, aux, stats = model(ids[:-1], targets=ids[1:])
    loss = fn.nll_loss(scores, ids[1:])
    report(label, 0, ids, scores, loss, aux, stats)
    return loss.item()


def checkInitial(cfg):
    expected = math.log(cfg.vocab)
    loss = initial(cfg, "sanity")
    if not math.isfinite(loss) or abs(loss-expected) > .25:
        raise ValueError(f"initial LM {loss:.4f} outside ln(V)={expected:.4f} ± 0.25")
    return loss


def audit(label, cfg):
    torch.manual_seed(17)
    model = Slate(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .95))
    rng = random.Random(42)
    raw = bytes(rng.choices(range(97, 113), k=192))
    codec = ByteRent.fit([raw], cfg.vocab)
    tokens = codec.encode(raw)
    assert codec.decode(tokens) == raw
    ids = torch.tensor([256, *tokens])
    for step in range(33):
        optimizer.zero_grad(set_to_none=True)
        scores, _, aux, stats = model(ids[:-1], targets=ids[1:])
        loss = fn.nll_loss(scores, ids[1:])
        if step in (0, 8, 32):
            for key, value in (("lmGrad", loss), ("auxGrad", aux)):
                grad, = torch.autograd.grad(value, model.lexicon, retain_graph=True)
                stats[key] = grad.norm()
            report(label, step, ids, scores, loss, aux, stats)
        (loss+aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()


if __name__ == "__main__":
    torch.set_num_threads(1)
    for size in ("proxy", "tiny"):
        for label, changes in (("legacy", dict(readout=False, semanticWeight=.1)),
                               ("oldHead", dict(readout=False)), ("unitStd", dict(readoutStd=1.)),
                               ("readoutOnly", dict(semanticWeight=.1)), ("fixed", {}),
                               ("lmOnly", dict(auxScale=0.)),
                               ("oneSweep", dict(sweeps=1)), ("noStores", dict(literal=False, semantic=False))):
            config = replace(sizes[size], **changes)
            if size == "proxy":
                initial(config, label)
            else:
                audit(label, config)
