import math
import tempfile
import time
import unittest
from pathlib import Path

import torch
from torch import nn

from bench3 import ledger, report, round13
from mind.model import Config, Transformer
from mindbench.run import flops_per_token
from tron3.delta import Delta
from tron3.interfaces import Features, Run
from tron3.model import Settings, Tron3


class DriverFoundationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_integer_ledger(self):
        for cost in (228092928, 231000000, 100003):
            web, chat = ledger.budgets(cost)
            record = ledger.ledger_record(cost, web, chat)
            self.assertLessEqual(abs(record['residuals']['actual_minus_target_total_flops'])*2, cost)
            self.assertTrue(record['checks']['all'])
        self.assertEqual(round13._as_exact_int(48066000000000001, 'test'), 48066000000000001)
        for value in (math.inf, math.nan, True, 1.5):
            with self.assertRaises(ValueError):
                round13._as_exact_int(value, 'test')

    def test_independent_mac_counts(self):
        tron = Tron3(Settings(vocab=257, width=32, layers=2, context=64))
        control = Transformer(Config(vocab=257, width=32, layers=2, context=64, inner=160))
        self.assertEqual(ledger.cost(tron), tron.flops())
        self.assertEqual(ledger.cost(control), flops_per_token(control))
        with torch.device('meta'):
            full = Tron3(Settings(vocab=8193, width=512, layers=8, context=512))
        self.assertEqual(ledger.cost(full), 228092928)

    def test_all_on_and_screen_plan(self):
        cfg = Settings(width=32)
        round13._assert_all_on(cfg)
        cfg.sleep = False
        with self.assertRaises(ValueError):
            round13._assert_all_on(cfg)
        plan = round13._screen_plan(10_000_000, 103, 64, 8, 600)
        self.assertTrue(plan['residual_within_one_lane'])
        self.assertLessEqual(abs(plan['residual_flops']), plan['lane_cost_flops'])

    def test_cursor_preserves_lane_major_tokens(self):
        x = torch.arange(12).reshape(4, 3)
        y = x + 100
        cursor = round13._TokenCursor(iter([(x, y)]), 4, 3, stage='test')
        segments = cursor.take(5) + cursor.take(7)
        obtained = torch.cat([a.T.reshape(-1) for a, _ in segments])
        labels = torch.cat([b.T.reshape(-1) for _, b in segments])
        torch.testing.assert_close(obtained, x.T.reshape(-1))
        torch.testing.assert_close(labels, y.T.reshape(-1))
        with self.assertRaisesRegex(RuntimeError, 'exhaustion'):
            cursor.take(1)

    def test_untouched_wrong_update_excludes_correct_answers(self):
        x = torch.zeros(32, 1, dtype=torch.long)
        x[:8, 0] = torch.tensor([8, 3, 9, 3, 10, 4, 11, 5])
        x[12, 0], x[13, 0], x[-1, 0] = 9, 7, 8
        y = torch.full_like(x, -100)
        y[-1, 0] = 3
        fields = round13._old_value_fields('untouched', x, y, torch.tensor([3]))
        self.assertEqual(fields['wrong_update_error'], 0)

    def test_additive_hook_removed_on_error(self):
        class Columns(nn.Module):
            def __init__(self):
                super().__init__()
                self.delta = Delta(Settings(width=32))
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.columns = Columns()
        model = Model()
        with self.assertRaises(RuntimeError):
            with round13._additive_delta(model):
                self.assertEqual(len(model.columns.delta._forward_hooks), 1)
                raise RuntimeError('test')
        self.assertEqual(len(model.columns.delta._forward_hooks), 0)

    def test_progress_and_output_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'run'
            run = Run(out, 'cpu', True, time.monotonic()+30)
            round13._prepare_run_dir(run, exclusive=True)
            adapter = round13._ProgressAdapter(lambda *args: None, run)
            adapter('web', 1, 2, {'loss': 1.})
            self.assertTrue((out / 'status.json').is_file())
            self.assertTrue((out / 'metrics.json').is_file())
            with self.assertRaises(FileExistsError):
                round13._prepare_run_dir(run, exclusive=True)
            with self.assertRaises(ValueError):
                adapter('web', 0, 2, {})

    def test_report_labels_toy(self):
        text = report.render({'toy': True, 'complete': False})
        self.assertIn('TOY SMOKE', text)
        self.assertIn('complete:', text)

    def test_learning_rate_and_optimizer(self):
        self.assertAlmostEqual(round13._learning_rate('web', 0, 0, 100), 0.000006)
        self.assertAlmostEqual(round13._learning_rate('chat', 99, 100, 100), 0.00003)
        model = nn.Linear(2, 2)
        opt = round13._optimizer(model, 'cpu')
        self.assertEqual(opt.defaults['betas'], (0.9, 0.95))
        self.assertEqual(opt.defaults['weight_decay'], 0.05)
        with self.assertRaises(ValueError):
            round13._learning_rate('web', 0, 101, 100)
        counters = {key: 1.0 for key in round13.REQUIRED_STATS}
        round13._check_stage_activity(counters)
        counters['replays'] = 0
        with self.assertRaisesRegex(ValueError, 'replays'):
            round13._check_stage_activity(counters)

    def test_training_masked_segments_and_missing_stats(self):
        class Learner(nn.Module):
            def __init__(self, stats=True):
                super().__init__()
                self.embedding = nn.Embedding(4, 4)
                self.with_stats = stats

            def forward(self, x):
                logits = self.embedding(x)
                self.cost = logits.square().mean()
                self.forecast_loss = logits.square().mean()
                self.stats = {k: logits.new_tensor(1.) for k in round13.REQUIRED_STATS} if self.with_stats else {}
                return logits, None

        model = Learner()
        opt = round13._optimizer(model, 'cpu')
        masked = (torch.tensor([[0], [1]]), torch.tensor([[-100], [-100]]))
        labeled = (torch.tensor([[2], [3]]), torch.tensor([[1], [0]]))
        before = model.embedding.weight.detach().clone()
        result = round13._train_update(model, opt, [masked, labeled], 'cpu', .001)
        self.assertEqual((result['tokens'], result['targets']), (4, 2))
        self.assertTrue(math.isfinite(result['loss']))
        self.assertFalse(torch.equal(before, model.embedding.weight))
        with self.assertRaisesRegex(ValueError, 'no valid targets'):
            round13._train_update(model, opt, [masked], 'cpu', .001)
        missing = Learner(False)
        with self.assertRaisesRegex(ValueError, 'activity statistics'):
            round13._train_update(missing, round13._optimizer(missing, 'cpu'),
                                  [labeled], 'cpu', .001)


if __name__ == '__main__':
    unittest.main()
