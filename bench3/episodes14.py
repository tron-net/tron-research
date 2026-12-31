"""Text-only episodic examples shared by both learners.

The generator owns the targets; the models only receive token IDs.  Gaps are
measured in tokenizer tokens, and distractors come from the supplied web tape.
"""
from dataclasses import dataclass
import random
import string


@dataclass(frozen=True)
class Episode:
    prompt: list[int]
    target: list[int]
    kind: str
    gap: int
    facts: int


def _word(rng):
    return ''.join(rng.choices(string.ascii_lowercase, k=7)).capitalize()


def make(codec, noise, *, seed, kind='recall', gap=64, facts=1):
    if kind not in ('recall', 'correction', 'rule', 'composition', 'aba'):
        raise ValueError('unknown episode kind')
    if gap < 0 or not 1 <= facts <= 64 or not noise:
        raise ValueError('invalid gap, fact count, or empty distractor tape')
    rng = random.Random(seed)
    words = set()
    def fresh():
        value = _word(rng)
        while value in words:
            value = _word(rng)
        words.add(value)
        return value
    keys = [fresh() for _ in range(facts)]
    values = [fresh() for _ in range(facts)]
    chosen = rng.randrange(facts)
    statements = [f'{k} lives in {v}.' for k, v in zip(keys, values)]
    answer = values[chosen]
    question = f'Where does {keys[chosen]} live?'
    if kind == 'correction':
        answer = fresh()
        statements.append(f'Correction: {keys[chosen]} now lives in {answer}.')
    elif kind == 'composition':
        answer = fresh()
        statements.append(f'{values[chosen]} is in the region of {answer}.')
        question = f'Which region is the home of {keys[chosen]} in?'
    elif kind == 'rule':
        # Infer left-versus-right selection from examples, then apply to a
        # fresh pair. Nothing in the query names the selected side.
        side = rng.randrange(2)
        for _ in range(3):
            pair = (fresh(), fresh())
            statements.append(f'For {pair[0]} and {pair[1]}, the answer is {pair[side]}.')
        pair = (fresh(), fresh())
        answer = pair[side]
        question = f'For {pair[0]} and {pair[1]}, what is the answer?'
    elif kind == 'aba':
        # Probe A after intervening unrelated B associations.
        statements.extend(f'{fresh()} works in {fresh()}.' for _ in range(facts))
    start = rng.randrange(len(noise))
    distractor = [noise[(start + i) % len(noise)] for i in range(gap)]
    prefix = codec.encode('User: ' + ' '.join(statements) + '\n')
    suffix = codec.encode('\n' + question + '\nTron:')
    return Episode(prefix + distractor + suffix, codec.reply(answer), kind, gap, facts)


def training_pair(episode):
    """Shift once; supervise the answer and end marker, never the prompt."""
    ids = episode.prompt + episode.target
    x = ids[:-1]
    labels = [-100] * (len(episode.prompt) - 1) + episode.target
    assert len(x) == len(labels)
    return x, labels
