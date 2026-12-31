"""Generated timelines and independent reference semantics."""
from dataclasses import dataclass
from .learn19 import instruction


@dataclass(frozen=True)
class Event:
    node: int
    value: int  # literal or action
    a: int = -1
    b: int = -1
    variant: int = 0

    def text(self, split):
        return instruction(self.value, split, self.variant)


@dataclass
class Episode:
    ops: dict
    phases: list
    leaves: list  # live, then copies
    detached: list


def generate(rng, f):
    ids = rng.permutation(64).tolist()
    sources, relays, leaves = ids[:8], ids[8:16], ids[16:16+2*f]
    live, copies = leaves[:f], leaves[f:]
    ops = dict(zip(relays, rng.integers(2, size=8).tolist()))
    for x, y in zip(live, copies):
        ops[x] = ops[y] = int(rng.integers(2))

    def other(layer, target):
        return int(rng.choice([i for i in layer if i != target]))

    def command(node, target, foil, copy=False):
        side, variant = rng.integers(2, size=2).tolist()
        a, b = (foil, target) if side else (target, foil)
        return Event(node, 2*int(copy)+side, a, b, variant)

    colors = dict(zip(sources, rng.permutation(8).tolist()))
    init = [Event(i, c) for i, c in colors.items()]
    links = [command(r, s, other(sources, s)) for r, s in zip(relays, sources)]
    r = int(rng.choice(relays))
    attach = [command(i, r, other(relays, r), i in copies) for i in leaves]
    for group in (init, links, attach):
        rng.shuffle(group)
    old = sources[relays.index(r)]
    new = other(sources, old)
    redirect = command(r, new, old)

    def shift():
        colors[new] = (colors[new] + int(rng.integers(1, 8))) % 8
        return Event(new, colors[new])

    unrelated = [s for s in sources if s not in (old, new)]
    noise = [shift()] + [Event(s, c) for s, c in zip(
        rng.choice(unrelated, 128).tolist(), rng.integers(8, size=128).tolist())]
    detached = rng.permutation(live)[:(f+1)//2].tolist()
    detach = [command(i, r, other(relays, r), True) for i in detached]
    return Episode(ops, [init+links+attach, [redirect], noise, detach+[shift()]], leaves, detached)


def reference(ep):
    # Store closures over either a fixed input or a late lookup.
    values = {}
    answers = []
    for phase in ep.phases:
        for e in phase:
            if e.a < 0:
                values[e.node] = lambda c=e.value: c
            else:
                target = e.a if e.value in (0, 2) else e.b
                get = (lambda t=target: values[t]()) if e.value < 2 else (
                    lambda c=values[target](): c)
                values[e.node] = lambda g=get, bit=ep.ops[e.node]: (g()+bit) % 8
        answers.append([values[i]() for i in ep.leaves])
    return answers
