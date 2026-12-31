"""Generated CPU probe of literal retrieval versus greedy untrained predictions."""

import json
from dataclasses import replace

import torch

from .experiments import grid
from .planar import SlateV4


@torch.inference_mode()
def probeRecall(length=262144, count=128, slots=2**18, ring=2**19, seed=37, tile=1024):
    """One shared prefix. Query values are never fed back to the model."""
    if length < 20*count or count < 1 or tile < 1:
        raise ValueError("need room for writes, overwrites and queries")
    rng = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = SlateV4(replace(grid("tiny")["broad"], slots=slots, ring=ring)).eval()
    keys = torch.randint(64, (count, 4), generator=rng)
    if len(keys.unique(dim=0)) != count:
        raise ValueError("duplicate key; choose another seed")
    answers = torch.randint(64, 128, (count,), generator=rng)
    writes = torch.cat((keys, answers[:, None]), 1)
    prefix = torch.randint(128, 240, (length-5*count,), generator=rng)
    prefix[:writes.numel()] = writes.flatten()
    latest = writes[::2].clone()
    latest[:, -1] ^= 1
    middle = length//2
    prefix[middle:middle+latest.numel()] = latest.flatten()
    answers[::2] = latest[:, -1]
    state = model.newState()
    for chunk in prefix.split(tile):
        model(chunk, state, lastOnly=True)

    def query(activeState, edited=False):
        # Guard breaks continuations. No key has a guard or edited byte.
        queries = torch.cat((torch.full((count, 1), 240), keys), 1)
        if edited:
            queries[:, -1] = 241
        logP, _, _, stats = model(queries.flatten(), activeState)
        return stats["candidate"][4::5], logP[4::5].argmax(1)

    edited, _ = query({k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()}, True)
    reset, _ = query(model.newState())
    candidate, greedy = query(state)
    hits = candidate == answers
    return dict(length=state["position"], count=count, slots=slots, ring=ring,
                exact=int(hits.sum()), latest=int(hits[::2].sum()), original=int(hits[1::2].sum()),
                greedy=int((greedy == answers).sum()), wrong=int(((candidate >= 0) & ~hits).sum()),
                editedHits=int((edited >= 0).sum()), resetHits=int((reset >= 0).sum()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for options in (dict(slots=128, ring=128), {}, dict(slots=2**22, ring=2**21)):
        print(json.dumps(probeRecall(**options)), flush=True)
