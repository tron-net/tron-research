"""Local delayed copy, fresh random symbols on every update."""
import time
import torch
from mind.model import Config, TronChat


def probe(model, steps=300, noisy=False):
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    start = time.perf_counter()
    hits = []
    for i in range(steps+1):
        target = torch.randint(16, (32,))
        x = torch.cat([target[None], torch.randint(16, (7, 32)) if noisy else torch.full((7, 32), 16), torch.full((1, 32), 16)])
        logits = model(x)[0][-1]
        if i == 0 and isinstance(model, TronChat):
            u = model.embedding(x)*32**.5
            features = model.planes[0](u, None)[0]
            out, (rate, bank) = model.columns(features, None)
            grad = torch.autograd.grad(out[-1].sum(), features, retain_graph=True)[0]
            print('nonzero bank', bank.ne(0).float().mean().item(),
                  'relative read', ((out-features).norm()/features.norm()).item(),
                  'first tick gradient', grad[0].norm().item())
        hits.append((logits.argmax(-1)==target).float().mean().item())
        if i == steps:
            break
        opt.zero_grad()
        torch.nn.functional.cross_entropy(logits, target).backward()
        opt.step()
    print(noisy, type(model).__name__, getattr(model.cfg, 'arm', ''), 'last 20 fresh batches',
          sum(hits[-20:])/20, 'tok/s', round(288*steps/(time.perf_counter()-start)), flush=True)


def profile(model):
    from statistics import median
    ids = torch.randint(17, (512, 4))
    fwd, bwd = [], []
    for _ in range(13):
        model.zero_grad(set_to_none=True)
        start = time.perf_counter()
        loss = model(ids)[0].square().mean()
        mid = time.perf_counter()
        loss.backward()
        fwd.append((mid-start)*1000)
        bwd.append((time.perf_counter()-mid)*1000)
    print(type(model).__name__, getattr(model.cfg, 'arm', ''), 'median ms forward/backward',
          round(median(fwd[3:]), 2), round(median(bwd[3:]), 2), flush=True)


def names(model):
    """Four fresh letters in a fixed byte prompt, scored through end of reply."""
    opt = torch.optim.AdamW(model.parameters(), lr=.004)
    hits = []
    for i in range(520):
        def literal(text):
            return torch.tensor(list(text.encode()))[:, None].expand(-1, 32)
        name = torch.randint(97, 113, (4, 32))
        x = torch.cat((literal('User: My name is '), name,
                       literal(".\nWhat's my name?\nTron: "), name))
        target = torch.cat((name, torch.full((1, 32), 256)))
        logits = model(x)[0][-5:]
        if i >= 500:
            hits.append((logits.argmax(-1) == target).all(0).float().mean().item())
            continue
        opt.zero_grad()
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten()).backward()
        opt.step()
    print(type(model).__name__, 'fresh names exact', sum(hits)/len(hits), flush=True)


def transfer(model):
    """Test whether repeated cues bootstrap copying in a longer prompt."""
    opt = torch.optim.AdamW(model.parameters(), lr=.0015)

    def literal(text):
        return torch.tensor(list(text.encode()))[:, None].expand(-1, 32)

    hits = []
    for i in range(1020):
        name = torch.randint(65, 81, (4, 32))
        before, after = (('Name: ', '. Name: ') if i < 700 else
                         ('User: My name is ', ".\nWhat's my name?\nTron: "))
        x = torch.cat((literal(before), name, literal(after), name))
        target = torch.cat((name, torch.full((1, 32), 256)))
        logits = model(x)[0][-5:]
        if i >= 1000:
            hits.append((logits.argmax(-1) == target).all(0).float().mean().item())
            continue
        opt.zero_grad()
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    print(type(model).__name__, 'curriculum names exact', sum(hits)/len(hits), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(11)
    probe(TronChat(Config(17, 32, 2)))
    from mind.fast import ARMS, FastTron, FastConfig
    torch.manual_seed(11)
    probe(TronChat(Config(17, 32, 2)), noisy=True)
    for arm in ARMS:
        torch.manual_seed(11)
        probe(FastTron(FastConfig(17, 32, 2, inner=160, arm=arm)), noisy=True)

    for cls, cfg in [(TronChat, Config(257, 32, 2)),
                     (FastTron, FastConfig(257, 32, 2, inner=160, arm='successor'))]:
        torch.manual_seed(11)
        profile(cls(cfg))
        torch.manual_seed(11)
        names(cls(cfg))
        torch.manual_seed(11)
        transfer(cls(cfg))
