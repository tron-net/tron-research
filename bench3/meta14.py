"""Differentiable answer-only episodic objective for the round-14 reader.

A sequence is split to bound temporary activation size.  Reader's memory state
is intentionally *not* detached between chunks: the answer loss can reach an
earlier write. The recurrent planes detach their own carry as in round 13.
The caller must start each unrelated episode with ``state=None``.
"""
from contextlib import nullcontext

import torch
from torch.nn import functional as F


def episodic_loss(model, x, labels, *, chunk=128):
    """Sum answer cross entropy across chunks, retaining the memory graph.

    ``x`` and ``labels`` are time-major tensors. A -100 label is ignored. The
    model is fed only token IDs: labels never select writes, reads or state.
    Each lane must contain at least one scored answer token.
    """
    if x.ndim != 2 or labels.shape != x.shape or not 0 < chunk <= model.cfg.context:
        raise ValueError('expected matching [time, batch] inputs and a valid chunk size')
    if x.size(0) == 0:
        raise ValueError('empty episode')
    # Validate/count while labels are on CPU in the data loader, avoiding a
    # device synchronization for every segment on CUDA.
    if labels.device.type != 'cpu':
        raise ValueError('labels must remain on CPU until their segment is used')
    mask = labels.ne(-100)
    counts = mask.sum(0)
    if (counts == 0).any():
        raise ValueError('each lane needs an answer target')
    total = int(counts.sum())
    state = None
    loss = None
    for start in range(0, len(x), chunk):
        end = min(start + chunk, len(x))
        segment_mask = mask[start:end].flatten()
        positions = segment_mask.nonzero(as_tuple=False).flatten()
        if getattr(model, 'supports_score_positions', False):
            logits, state = model(x[start:end], state, score_positions=positions)
        else:
            logits, state = model(x[start:end], state)
        if positions.numel() == 0:
            continue
        ys = labels[start:end].flatten().index_select(0, positions).to(
            device=x.device, dtype=torch.long, non_blocking=True)
        if not getattr(model, 'supports_score_positions', False):
            logits = logits.flatten(0, 1).index_select(0, positions.to(x.device))
        term = F.cross_entropy(logits.float(), ys, reduction='sum')
        loss = term if loss is None else loss + term
    return loss / total, state


def update(model, optimizer, x, labels, *, chunk=128, amp=True):
    """One episode per optimizer step; return its detached mean loss."""
    optimizer.zero_grad(set_to_none=True)
    autocast = (torch.autocast('cuda', dtype=torch.bfloat16)
                if amp and x.device.type == 'cuda' else nullcontext())
    with autocast:
        loss, _ = episodic_loss(model, x, labels, chunk=chunk)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.detach()
