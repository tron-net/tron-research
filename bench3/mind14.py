"""Held-out, teacher-forced exact-answer probes for text memory episodes."""
import torch

from .episodes14 import make


@torch.inference_mode()
def exact(model, episode, chunk=128):
    """Score greedy tokens on the gold prefix, including end-of-turn.

    With a deterministic decoder these all match iff greedy decoding produces
    the complete target.  No answer or task metadata is passed to the model.
    """
    if not episode.prompt or not episode.target:
        raise ValueError('empty prompt or target')
    if not 0 < chunk <= model.cfg.context:
        raise ValueError('invalid chunk size')
    device = model.embedding.weight.device
    source = torch.tensor(episode.prompt, dtype=torch.long, device=device)[:, None]
    state = None
    for part in source.split(chunk):
        logits, state = model(part, state)
    predictions = [logits[-1, 0].argmax()]
    # Feed gold prefix only after predicting its next token.
    for token in episode.target[:-1]:
        ids = torch.full((1, 1), token, dtype=torch.long, device=device)
        logits, state = model(ids, state)
        predictions.append(logits[-1, 0].argmax())
    target = torch.tensor(episode.target, device=device)
    return bool(torch.stack(predictions).eq(target).all().cpu())


def probe(model, codec, noise, *, kind='recall', gap=64, facts=1,
          trials=16, seed=100_000, chunk=128):
    """Report exact counts; callers decide how to aggregate across seeds."""
    if trials < 1:
        raise ValueError('trials must be positive')
    model.eval()
    hits = sum(exact(model, make(codec, noise, seed=seed+i, kind=kind,
                                 gap=gap, facts=facts), chunk=chunk)
               for i in range(trials))
    return {'kind': kind, 'gap': gap, 'facts': facts, 'correct': hits,
            'total': trials, 'accuracy': hits / trials,
            'beyond_context': gap >= model.cfg.context}
