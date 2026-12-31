import unittest

import torch

from mindbench.circuit12 import audit
from mindbench.session12 import Session
from mindbench.state12 import evaluate, retention, twins


class State(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.a, self.b, self.codec = Session(None, None, True).pair('web')

    def test_quiet_control(self):
        sweep = retention(self.b)
        self.assertIn(65536, sweep)
        self.assertTrue(all(score <= .5 for score in sweep.values()))

    def test_twins(self):
        for task, revise in [('latch', False), ('noisy_latch', False), ('recall', False), ('recall', True)]:
            x, gold = twins(task, 128, 8, 11, revise)
            self.assertTrue(torch.equal(x[16:, :8], x[16:, 8:]))
            self.assertTrue((gold[:8] != gold[8:]).all())
            for history, label in zip(x.T, gold):
                if task == 'recall':
                    pos = torch.where(history[:-1] == history[-1])[0][-1]
                    self.assertEqual(history[pos+1], label)
                else:
                    self.assertEqual(history[0], label)
            result = evaluate(self.b, x, gold)
            self.assertEqual(result['both'], 0)
            self.assertEqual(result['swapped'], result['correct'])
            self.assertIn('clear_planes', evaluate(self.a, x, gold))

    @torch.inference_mode()
    def test_hooks(self):
        ids = list(range(70))
        orig = self.a(torch.tensor(ids)[:, None])[0]
        result = audit(self.a, self.codec, ids)
        for rates in result['selection_fraction']:
            self.assertAlmostEqual(sum(rates), 2, places=5)
        self.assertIn('no_inhibition', result['cost_bpb'])
        self.assertEqual(self.a.columns.inhibition, 2.)
        self.assertIn('no_columns', result['cost_bpb'])
        torch.testing.assert_close(orig, self.a(torch.tensor(ids)[:, None])[0])
