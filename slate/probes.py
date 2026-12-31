"""Generated ID-level tasks; no teacher forcing or answer-seeded continuations."""

import random
import time

import torch


def example(task, seed):
    rng = random.Random(seed)
    key = rng.sample(range(65, 91), 4)
    answer = rng.sample(range(128, 256), 16 if task == "copy" else 1)
    if task == "associative":
        # Repeat only two cue IDs, below the literal column's minimum tag.
        source = [60, *key[:2], 61, *answer]
        query = [63, *key[:2], 58]
    else:
        source = [60, *key, *answer]
        query = [63, *key]
    return source, query, answer


def promptTiles(source, query, distance, seed, tile, device):
    rng = random.Random(seed + 1000000)
    # Distinct two-byte keys and one-byte values for the distractor bindings.
    distractors = []
    used = {tuple(source[1:3])}
    while len(distractors) < 8:
        key = tuple(rng.sample(range(65, 91), 2))
        if key not in used:
            used.add(key)
            distractors.append([60, *key, 61, rng.randrange(128, 256)])
    middle = [token for pair in distractors for token in pair][:distance]
    buffer = [256, *source, *middle]
    remaining = distance - len(middle)
    while remaining > 0:
        count = min(remaining, tile)
        buffer.extend(rng.choices(range(32, 127), k=count))
        remaining -= count
        while len(buffer) >= tile:
            yield torch.tensor(buffer[:tile], device=device)
            buffer = buffer[tile:]
    buffer.extend(query)
    yield from torch.tensor(buffer, device=device).split(tile)


@torch.inference_mode()
def probe(model, distances, trials, tile, device):
    rows = []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        for distance in distances:
            for task in ("needle", "copy", "associative"):
                start = time.monotonic()
                exact = correct = total = literal = 0
                nll = 0.
                for trial in range(trials):
                    seed = 9173 + trial
                    source, query, answer = example(task, seed)
                    state = None
                    for block in promptTiles(source, query, distance, seed, tile, device):
                        out, state, _, stats = model(block, state, lastOnly=True)
                    nll -= out[-1, answer[0]].item()
                    if "candidate" in stats:
                        literal += int(stats["candidate"][-1].item() == answer[0])
                    generated = []
                    for i in range(len(answer)):
                        token = out[-1].argmax().view(1)
                        generated.append(token)
                        if i+1 < len(answer):
                            out, state, _, _ = model(token, state, lastOnly=True)
                    actual = torch.cat(generated).tolist()
                    exact += actual == answer
                    correct += sum(a == b for a, b in zip(actual, answer))
                    total += len(answer)
                rows.append(dict(task=task, distance=distance, trials=trials, exact=exact/trials,
                                 tokenAccuracy=correct/total, firstNll=nll/trials,
                                 firstLiteral=literal/trials if "candidate" in stats else None,
                                 seconds=time.monotonic()-start))
                print(rows[-1], flush=True)
    return rows
