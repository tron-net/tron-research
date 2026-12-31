"""Shared unannotated inputs and shifted loss targets for both learners."""
import random
from itertools import chain, islice

import torch

from mind.filters import Codec
from slate.data import documents
from .data import memory


def chats():
    from datasets import load_dataset
    for repo in ('HuggingFaceTB/smol-smoltalk', 'HuggingFaceTB/smoltalk'):
        try:
            args = ('all',) if repo.endswith('/smoltalk') else ()
            ds = load_dataset(repo, *args, split='train', streaming=True)
            for row in ds:
                yield row['messages']
        except Exception as error:
            print(repo, 'unavailable', error)
    raise RuntimeError('No more chat data available')


def prepare(web, toy, *, bpe=False, codec=None):
    if not toy or bpe or (codec is not None and codec.bpe is not None):
        import tokenizers  # Fail before opening either remote stream.

    held = list(islice(web, 2 if toy else 32))
    excluded = set(held)
    training = (doc for doc in web if doc not in excluded)
    sample = list(islice(training, 4 if toy else 1500))
    if codec is None:
        codec = Codec.fit(sample) if not toy or bpe else Codec()
    if codec.bpe is not None:
        print(f'Byte-level BPE ready: {codec.end} tokens, tokenizers {tokenizers.__version__}')
    return codec, held, sample, chain(sample, training)


def web_batches(codec, docs, length, batch):
    buf = []
    size = (length+1)*batch
    for doc in docs:
        buf.extend(codec.encode(doc.decode()))
        buf.append(codec.end)
        while len(buf) >= size:
            ids = torch.tensor(buf[:size], dtype=torch.int32).view(batch, -1).T.contiguous()
            del buf[:size]
            yield ids[:-1], ids[1:]


def turns(messages):
    prompt = None
    for item in messages:
        if item['role'] == 'user':
            prompt = item['content']
        elif item['role'] == 'assistant' and prompt:
            yield prompt, item['content']
            prompt = None


def chat_batches(codec, conversations, noise, length, batch, seed):
    rng = random.Random(seed)
    dialogs = (list(turns(m)) for m in conversations)
    while True:
        xs, ys = [], []
        for _ in range(batch):
            ids, labels = [], []
            while len(ids) < length+1:
                mode = rng.random()
                if mode < .08:
                    # Interleave a real exchange so the delayed question also
                    # occurs as a separate user turn during instruction tuning.
                    exchange = next(dialogs)
                    if not exchange:
                        continue
                    text, reply = exchange[0]
                    fact, question, target = memory(codec, rng, noise, 0, separate=True)
                    combined, answer = codec.prompt(fact+'\n'+text), codec.reply(reply)
                    total = len(combined)+len(answer)+len(question)+len(target)
                    if total > length+1-len(ids):
                        continue
                    examples = [(combined, answer), (question, target)]
                elif mode < .32:
                    gap = rng.choice((0, 4, 16, 48, length//3, length//2))
                    examples = [memory(codec, rng, noise, gap)]
                else:
                    examples = ((codec.prompt(q), codec.reply(a)) for q, a in next(dialogs))
                for prompt, answer in examples:
                    if len(prompt) >= length or not answer:
                        break
                    if ids and len(ids)+len(prompt)+len(answer) > length+1:
                        break
                    ids.extend(prompt + answer)
                    labels.extend([-100]*len(prompt) + answer)
                if ids and len(ids) >= length//2:
                    break
            pad = max(0, length+1-len(ids))
            xs.append((ids + [codec.end]*pad)[:length])
            ys.append((labels + [-100]*pad)[1:length+1])
        yield tuple(torch.tensor(v, dtype=torch.int32).T.contiguous() for v in (xs, ys))


def sources():
    return documents('fineweb'), chats()


def split_chat(codec, conversations, context, count):
    """Reserve whole initial conversations. Drop any training dialogue
    containing an exact held-out question/answer pair.
    """
    blocked, held = set(), []
    for messages in islice(conversations, count):
        for q, a in turns(messages):
            if (q, a) in blocked:
                continue
            blocked.add((q, a))
            prompt = codec.prompt(q)
            reply = codec.reply(a)[:-1]  # text only, no synthetic end marker
            if reply and len(prompt)+len(reply)-1 <= context:
                held.append((prompt, reply, len((' '+a).encode())))
    if not held:
        raise ValueError('No complete chat replies fit the evaluation context')
    training = (m for m in conversations if blocked.isdisjoint(turns(m)))
    return held, training
