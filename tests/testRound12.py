import contextlib
import io
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from mind.chat import load
from mind.fast import ARMS, FastConfig, FastTron
from mind.filters import Codec
from mindbench.curriculum import batches, drill, windows
from mindbench.data import memory
from mindbench.round12 import Trainer, block, likelihood, objective, run, score
from mindbench.run import flops_per_token, toy_sources


class Round12(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)

    def testStreaming(self):
        ids = torch.randint(257, (147, 3))
        for arm in ARMS:
            model = FastTron(FastConfig(width=32, layers=2, inner=160, arm=arm))
            logits, tail = model(ids)
            state, parts = None, []
            for part in ids.split([1, 70, 1, 75]):
                pred, state = model(part, state)
                parts.append(pred)
            torch.testing.assert_close(logits, torch.cat(parts), atol=2e-5, rtol=2e-5)
            for a, b in zip(state, tail):
                torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
            self.assertFalse(state[0][1].requires_grad)
            changed = ids.clone()
            changed[49:] = 0
            torch.testing.assert_close(logits[:49], model(changed)[0][:49])

    def testLongGradient(self):
        model = FastTron(FastConfig(width=32, layers=2, inner=160))
        ids = torch.ones(1536, 1, dtype=torch.long)
        ids[0] = 2
        with torch.autocast('cpu', dtype=torch.bfloat16):
            logits, _ = model(ids)
        # Inspect the first layer, avoiding the tied embedding output gradient.
        x = model.embedding(ids)
        y, _ = model.layers[0](x, None)
        grad = torch.autograd.grad(y[-1].sum(), x)[0]
        self.assertGreater(grad[0].norm().item(), 0)
        logits.float().square().mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))

    def testBudget(self):
        with torch.device('meta'):
            for arm in ARMS:
                model = FastTron(FastConfig(vocab=8193, inner=2560, arm=arm))
                self.assertLess(abs(sum(p.numel() for p in model.parameters())/36200000-1), .1)
                self.assertLessEqual(flops_per_token(model), 228100000)

    def testTrainingPath(self):
        ids = torch.randint(257, (192, 2))
        for arm in ARMS:
            model = FastTron(FastConfig(width=32, layers=2, inner=160, arm=arm))
            forward = torch.compile(block, backend='eager', fullgraph=True)
            a = model.training_logits(ids, forward)
            b = model(ids)[0]
            torch.testing.assert_close(a, b)
            grads = [torch.autograd.grad(objective(x, ids), tuple(model.parameters())) for x in (a, b)]
            for u, v in zip(*grads):
                torch.testing.assert_close(u, v)
        trainer = Trainer(model, arm, (block, objective))
        trainer.begin('web')
        trainer.pending.append(torch.tensor([0., float('nan')]))
        with self.assertRaises(FloatingPointError):
            trainer.flush()

    def testPerplexityAndRanking(self):
        self.assertAlmostEqual(likelihood(dict(bytes=8, tokens=4, bpb=1))['ppl'], 4.)
        def candidate(rate):
            return dict(tokens_per_second=rate, web=dict(held_web=dict(bpb=1.3)))
        self.assertLess(score(candidate(90000)), score(candidate(75000)))

    def testPacking(self):
        codec = Codec()
        noise = list(range(256))*10
        x, y = next(batches('web', codec, toy_sources()[0], noise, 512, 2, 1))
        self.assertTrue((x >= 0).all())
        mask = y[:-1] >= 0
        self.assertTrue(torch.equal(x[1:][mask], y[:-1][mask]))
        for original, restored in zip((x, y), windows(windows((x, y), 512), 1536)):
            self.assertTrue(torch.equal(original, restored))
        for progress in (0., .9):
            with patch('mindbench.curriculum.memory', wraps=memory) as mock:
                rng = random.Random(11)
                for _ in range(100):
                    drill(codec, noise, rng, 1536, progress, False)
                gaps = {call.args[-1] for call in mock.call_args_list}
                self.assertEqual(max(gaps), 64 if not progress else 1100)
                if progress:
                    self.assertTrue({576, 1088} <= gaps)

    def testExperiment(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            run(root, None, True)
            report = json.loads((root/'metrics.json').read_text())
            self.assertEqual(report['winner'], min(ARMS, key=lambda a: score(report['screen'][a])))
            self.assertTrue(report['comparison']['budget_matched'])
            for phase in ('screen', 'full'):
                for stage in ('web', 'chat'):
                    stats = [v[stage] for v in report[phase].values()]
                    self.assertEqual(len({s['sha256'] for s in stats}), 1)
                    self.assertFalse(any(s['replay_steps'] for s in stats))
                    for s in stats:
                        self.assertAlmostEqual(s['held_web']['ppl'], math.exp(s['held_web']['loss']))
                        self.assertGreater(s['tokens_per_second'], 0)
            for arm in ARMS:
                model, _ = load(root/'screen'/arm/'chat.pt', 'cpu')
                self.assertEqual(model.cfg.arm, arm)
            for name in ('screen_table.md', 'side_by_side.txt', 'side_by_side_matched.txt'):
                self.assertTrue((root/name).stat().st_size)
            with self.assertRaises(FileExistsError):
                run(root, None, True)
