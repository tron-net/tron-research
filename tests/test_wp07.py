import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from bench3 import probes, tasks
from mind.filters import Codec
from mind.model import Config, Transformer
from mindbench import state12
from tron3.chat import Profiles
from tron3.interfaces import Run
from tron3.model import Settings, Tron3


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(11)
        self.tron = Tron3(Settings(width=32, vocab=257, layers=2, context=32))
        self.control = Transformer(Config(width=32, vocab=257, layers=2,
                                          context=32, inner=160))
        self.codec = Codec()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Run(Path(self.tmp.name), 'cpu', True, time.monotonic() + 300)

    def test_cases_and_revisions(self):
        for task in tasks.TASKS:
            x, y = tasks.cases(task, 64, 128, 11)
            a, b = tasks.cases(task, 64, 128, 11)
            self.assertTrue(torch.equal(x, a) and torch.equal(y, b))
            self.assertEqual(x.shape, (64, 128))
            self.assertEqual(x.dtype, torch.long)
            self.assertEqual(x.device.type, 'cpu')
            self.assertTrue(((0 <= x) & (x < 32)).all())
            if task in ('revision', 'untouched'):
                old = probes._old_values_before_revision(x)
                if task == 'revision':
                    self.assertTrue(torch.equal(x[12], x[-1]))
                    self.assertTrue(torch.equal(x[13], y[-1]))
                    self.assertTrue((old != y[-1]).all())
                else:
                    self.assertTrue((x[12] != x[-1]).all())
                    self.assertTrue(torch.equal(old, y[-1]))
        with self.assertRaises(ValueError):
            tasks.cases('revision', 14, 2, 11)

    def test_twins_and_mixed_cues_have_observable_labels(self):
        for task in ('latch', 'noisy_latch', 'recall'):
            x, y = state12.twins(task, 64, 20, 11)
            self.assertTrue(torch.equal(x[16:, :20], x[16:, 20:]))
            self.assertTrue((y[:20] != y[20:]).all())
        x, y = probes._mixed_cases(32, 512, 11)
        for lane in range(x.shape[1]):
            query = int(x[-1, lane]) - 6
            events = x[:8, lane]
            matches = events[(events >= 2 + 2 * query) &
                             (events <= 3 + 2 * query)]
            self.assertGreater(len(matches), 0)
            self.assertEqual(int(y[lane]), int(matches[-1]) - 2 - 2 * query)

    def test_rolling_transformer_and_byte_denominator(self):
        ids = torch.randint(257, (45, 2))
        with torch.inference_mode():
            actual, suffix = probes._control_stream(self.control, ids, all_logits=True)
            expected = torch.cat([self.control(ids[max(0, i-31):i+1])[0][-1:]
                                  for i in range(len(ids))])
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        self.assertTrue(torch.equal(suffix, ids[-32:]))
        self.assertEqual(probes._bpb(torch.tensor([2., 4.]), torch.tensor([1, 2])), 2.)

    def test_profile_resume_swap_delete_and_bounded_state(self):
        x = torch.randint(257, (80, 2))
        with torch.inference_mode(), tempfile.TemporaryDirectory() as root:
            db = Profiles(root)
            expected = self.tron(x)[0]
            states = [self.tron(x[:40, i:i+1])[1] for i in range(2)]
            for i, state in enumerate(states):
                db.save(str(i), state)
            for i in range(2):
                own = self.tron(x[40:, i:i+1], db.load(str(i)))[0]
                torch.testing.assert_close(own[:, 0], expected[40:, i], atol=2e-5, rtol=2e-5)
                swapped = self.tron(x[40:, i:i+1], db.load(str(1-i)))[0]
                self.assertGreater(float((own-swapped).abs().max()), 0)
                db.delete(str(i))
                self.assertIsNone(db.load(str(i)))
            self.assertEqual(probes._state_bytes(states[0]),
                             probes._state_bytes(self.tron(x[:79, :1])[1]))

    def test_reward_only_at_feedback_and_reversal(self):
        env = probes._reward_environment(2, 11)
        seen = []
        original = self.tron.forward
        def forward(ids, state=None, reward=None):
            seen.append(None if reward is None else reward.clone())
            return original(ids, state, reward)
        tally = probes._Tally(self.run, self.tron, self.control, self.codec, lambda *args: None)
        with patch.object(self.tron, 'forward', side_effect=forward), torch.inference_mode():
            correct, actions, positions = probes._reward_rollout(
                tally, self.tron, probes._symbol_mapping(self.tron, self.control, self.codec),
                env, 'matching', 'reward', 0, 16)
        self.assertEqual(len(seen), 32)
        for i in range(16):
            self.assertEqual(float(seen[2*i].abs().sum()), 0)
            self.assertEqual(float(seen[2*i+1][:-1].abs().sum()), 0)
            torch.testing.assert_close(seen[2*i+1][-1], correct[i].float()*2-1)
            self.assertEqual(positions[i], env['delays'][i]+1)
            expected = torch.as_tensor(env['cues'][i]) ^ torch.as_tensor(env['flip']) ^ (i >= 8)
            self.assertTrue(torch.equal(correct[i], actions[i] == expected))
        self.assertEqual(probes._first_two_after_reversal(torch.zeros(16, 2, dtype=torch.bool)), 9)

    def test_mode_hook_and_timeout_restoration(self):
        self.tron.train()
        self.tron.logic.eval()
        before = [m.training for m in self.tron.modules()]
        with self.assertRaisesRegex(RuntimeError, 'failure'):
            with probes._eval_modes(self.tron), probes._logic_bypass(self.tron):
                raise RuntimeError('failure')
        self.assertEqual(before, [m.training for m in self.tron.modules()])
        self.assertEqual(len(self.tron.logic._forward_hooks), 0)
        expired = Run(Path(self.tmp.name), 'cpu', True, time.monotonic()-1)
        with self.assertRaises(TimeoutError):
            probes.suite(expired, self.tron, self.control, self.codec, lambda *args: None)

    def test_toy_suite_complete(self):
        stages = {}
        def progress(stage, done, total, metrics):
            self.assertLessEqual(stages.get(stage, 0), done)
            self.assertLessEqual(done, total)
            stages[stage] = done
            json.dumps(metrics, allow_nan=False)
        rows = probes.suite(self.run, self.tron, self.control, self.codec, progress)['rows']
        self.assertEqual(rows, json.loads((self.run.out / 'probes.json').read_text())['rows'])
        for row in rows:
            probes.validate_row(row)
        families = {row['task'].split()[0] for row in rows}
        self.assertTrue({'latch', 'noisy_latch', 'recall', 'revision', 'untouched',
                         'mixed_cues', 'profiles', 'aba', 'reward', 'context', 'decode'} <= families)
        self.assertEqual({r['seed'] for r in rows}, {11, 29})
        for row in rows:
            if row['metric'].startswith('forgetting_pre_minus_post'):
                tag = row['metric'].split(' ', 1)[1]
                pre = next(r for r in rows if r['task'] == 'aba' and r['seed'] == row['seed']
                           and r['metric'] == 'pre_accuracy_constrained '+tag)
                post = next(r for r in rows if r['task'] == 'aba' and r['seed'] == row['seed']
                            and r['metric'] == 'post_accuracy_constrained '+tag)
                self.assertAlmostEqual(row['tron'], pre['tron']-post['tron'])


if __name__ == '__main__':
    unittest.main()
