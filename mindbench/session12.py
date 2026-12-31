"""Shared paired budgets, read-only r11 inputs and incremental experiment records."""
from dataclasses import asdict
import json
from time import monotonic

import torch

from mind.chat import load
from mind.filters import Codec
from mind.model import Config, Transformer, TronChat
from .run import flops_per_token


def write_json(path, record):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


class Session:
    def __init__(self, out, old, toy):
        self.out, self.old, self.toy = out, old, toy
        self.device = 'cpu' if toy else 'cuda'
        self.start = monotonic()
        self.spec = None
        self.costs = {}

    @staticmethod
    def match(tron, transformer, length):
        def ledger(model):
            f = flops_per_token(model)
            if isinstance(model, Transformer):
                c = model.cfg
                if length > c.context:
                    raise ValueError('Training exceeds positional table')
                f -= 6*c.width*c.layers*(c.context-length)
            return dict(parameters=sum(p.numel() for p in model.parameters()), flops_per_token=f)
        a, b = ledger(tron), ledger(transformer)
        if any(abs(a[k]/b[k]-1) > .05 for k in a):
            raise ValueError(f'Unmatched budgets {a} vs {b}')
        return dict(tron=a, transformer=b, length=length)

    def pair(self, stage):
        paths = {'web': ('web.pt', 'transformer-web-eqflops.pt'),
                 'chat': ('chat.pt', 'transformer-eqflops.pt')}[stage]
        if self.toy:
            codec = Codec()
            cfg = Config(width=32, layers=2, context=32, inner=160)
            torch.manual_seed(11)
            a = TronChat(cfg).eval()
            torch.manual_seed(11)
            b = Transformer(cfg).eval()
        else:
            (a, codec), (b, other) = [load(self.old / p, self.device) for p in paths]
            if (type(a) is not TronChat or type(b) is not Transformer or
                    codec.end != 8192 or codec.spec != other.spec or
                    self.spec not in (None, codec.spec) or
                    any((m.cfg.width, m.cfg.layers, m.cfg.context, m.cfg.vocab)
                        != (512, 8, 512, 8193) for m in (a, b))):
                raise ValueError(f'Incompatible r11 pair {paths}')
            self.spec = codec.spec
        self.costs[stage] = self.match(a, b, a.cfg.context)
        return a, b, codec

    def emit(self, name, rows, details):
        write_json(self.out / f'{name}.json',
                   dict(toy=self.toy, elapsed=monotonic()-self.start, checkpoints=self.costs,
                        rows=rows, details=details))

    def save(self, name, model, step):
        path = self.out / f'{name}.pt'
        temp = path.with_suffix('.tmp')
        torch.save(dict(config=asdict(model.cfg), architecture=type(model).__name__,
                        step=step, weights=model.state_dict(), codec=self.spec if model.cfg.vocab == 8193 else None), temp)
        temp.replace(path)

    @staticmethod
    def progress(label, done, total, start):
        elapsed = monotonic() - start
        eta = elapsed*(total-done)/done
        print(f'{label} {done}/{total} elapsed={elapsed:.1f}s ETA={eta:.1f}s', flush=True)
