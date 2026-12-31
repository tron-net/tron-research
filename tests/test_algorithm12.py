import unittest
from unittest.mock import Mock

import numpy as np
import torch

from mindbench.algorithm12 import TASKS, accuracy, examples, models, run
from mindbench.run import flops_per_token


class Algorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_generators(self):
        for task in TASKS:
            x, y = examples(task, 256, 4, np.random.default_rng(1))
            for lane, labels in zip(x.T.tolist(), y.T.tolist()):
                if task == 'copy':
                    self.assertEqual(labels[-1], lane[0])
                elif task == 'recall':
                    self.assertEqual(labels[-1], lane[lane.index(lane[-1])+1])
                elif task == 'dyck':
                    stack = []
                    for token, label in zip(lane, labels):
                        if token == 2:
                            self.assertEqual(label, stack.pop())
                        else:
                            stack.append(token)
                            self.assertEqual(label, -100)
                    self.assertEqual(lane[-1], 2)
                elif task in ('latch', 'noisy_latch'):
                    state = None
                    for token, label in zip(lane, labels):
                        if token < 2:
                            state = token
                        self.assertEqual(label, state)
                elif task == 'count':
                    self.assertEqual(labels[-1], int(sum(lane) > len(lane)//2))
                else:
                    self.assertEqual(labels[-1], sum(lane) % (2 if task == 'parity' else 5))

    def test_budget_and_carry(self):
        for toy in (True, False):
            arms = models(toy, 11, True)
            x, y = examples('recall', 256, 4, np.random.default_rng(11))
            for name in ('tron', 'hebbian'):
                model = arms[name].eval()
                for metric in (flops_per_token, lambda m: sum(p.numel() for p in m.parameters())):
                    self.assertAlmostEqual(metric(model)/metric(arms['transformer']), 1., delta=.05)
                with torch.no_grad():
                    one = model(x)[0]
                    a, state = model(x[:17])
                    b, _ = model(x[17:], state)
                    torch.testing.assert_close(one, torch.cat((a, b)), atol=1e-4, rtol=1e-4)
            control = arms['transformer']
            self.assertEqual(accuracy(control, x, y), accuracy(control, x[-64:], y))

    def test_toy(self):
        ctx = Mock(toy=True, device='cpu')
        ctx.match.return_value = {}
        run(ctx)
        name, rows, details = ctx.emit.call_args.args
        self.assertEqual(name, 'algorithm')
        self.assertEqual(len(rows), 3*len(TASKS))
        self.assertIn('hebbian', details['records']['recall'][0]['accuracy'][1024])
        self.assertEqual(ctx.save.call_count, 2*len(TASKS)+1)
