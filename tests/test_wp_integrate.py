import tempfile
import unittest
from pathlib import Path

import torch

from tron3.chat import Profiles
from tron3.model import Settings, SWITCHES, Tron3


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(11)
        self.model = Tron3(Settings(width=32, layers=2, vocab=32, context=128))

    def test_long_stream_and_lanes(self):
        x = torch.randint(32, (267, 2))
        with torch.no_grad():
            whole, state = self.model(x)
            pieces, carry = [], None
            for part in x.split(37):
                y, carry = self.model(part, carry)
                pieces.append(y)
            torch.testing.assert_close(whole, torch.cat(pieces), atol=2e-5, rtol=2e-5)
            steps, carry = [], None
            for part in x.split(1):
                y, carry = self.model(part, carry)
                steps.append(y)
            torch.testing.assert_close(whole, torch.cat(steps), atol=2e-5, rtol=2e-5)
            alone, _ = self.model(x[:, :1])
            torch.testing.assert_close(whole[:, :1], alone, atol=2e-5, rtol=2e-5)
            for value in state[1].values():
                self.assertFalse(value.requires_grad)
                self.assertEqual(value.untyped_storage().nbytes(), value.numel() * value.element_size())

    def test_switches_and_forecast_gradient(self):
        x = torch.randint(32, (48, 2))
        for flag in SWITCHES:
            setattr(self.model.cfg, flag, False)
            y, state = self.model(x)
            self.assertTrue(torch.isfinite(y).all(), flag)
            self.assertIsInstance(state[1], dict)
            setattr(self.model.cfg, flag, True)
        for flag in SWITCHES:
            setattr(self.model.cfg, flag, False)
        self.model(x)
        self.assertEqual(float(self.model.forecast_loss), 0.)
        for flag in SWITCHES:
            setattr(self.model.cfg, flag, True)
        y, _ = self.model(x)
        (y.square().mean() + self.model.cost + self.model.forecast_loss).backward()
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_sleep_without_episode_and_profile(self):
        self.model.cfg.episodes = False
        x = torch.randint(32, (40, 1))
        with torch.no_grad(), tempfile.TemporaryDirectory() as directory:
            y, state = self.model(x)
            self.assertIn('slow', state[1])
            db = Profiles(Path(directory))
            db.save('person', state)
            expected, _ = self.model(x, state)
            actual, _ = self.model(x, db.load('person'))
            torch.testing.assert_close(actual, expected)
            db.delete('person')
            self.assertIsNone(db.load('person'))

    def test_full_cost(self):
        with torch.device('meta'):
            model = Tron3(Settings(width=512, layers=8, vocab=8193, context=512))
        self.assertEqual(model.flops(), 228092928)


if __name__ == '__main__':
    unittest.main()

class DriverComparisonTests(unittest.TestCase):
    def test_historical_comparison_before_and_after_final(self):
        import time
        from unittest.mock import patch
        from bench3 import round13
        from mind.filters import Codec
        from tron3.interfaces import Run

        torch.set_num_threads(1)
        codec = Codec()
        tensor = torch.randint(codec.end + 1, (128, 2), dtype=torch.long)
        batch = (tensor, tensor.clone())
        class Repeating:
            def __iter__(self):
                while True:
                    yield batch
        def inputs():
            return {'codec': codec, 'held': [b'one'], 'held_chat': [],
                    'noise': [1], 'test_noise': [1], 'long_enough': lambda x: x,
                    'web_data': Repeating(), 'chat_data': Repeating(),
                    'batch': 2, 'length': 128, 'holdout': {}, 'hashes': {}}
        stat = {'bytes': 1, 'tokens': 1, 'bpb': 1.0, 'replies': 1}
        for chat_tokens in (400, 600):
            with self.subTest(chat_tokens=chat_tokens), tempfile.TemporaryDirectory() as root:
                control = round13._make_control(codec.end + 1, width=32, layers=2,
                                                 context=128, device='cpu', seed=11)
                historical = {'web_tokens': 512, 'chat_tokens': chat_tokens,
                              'total_tokens': 512 + chat_tokens,
                              'web_flops': 512, 'chat_flops': chat_tokens,
                              'total_flops': 512 + chat_tokens}
                old = {'historical': historical, 'held_reference': {}, 'metrics': {},
                       'stats': {'transformer': {}}, 'prefix_expected': {}}
                with patch.object(round13, '_validate_old', return_value=(old, control, control, codec)), \
                     patch.object(round13, '_build_inputs', side_effect=lambda *a: inputs()), \
                     patch.object(round13, 'screen', return_value={'arms': {}}), \
                     patch('bench3.probes.suite', return_value={'rows': [dict(task='smoke', metric='accuracy', unit='fraction', higher=True, tron=0., transformer=0., n=1, seed=11, notes='test')]}), \
                     patch('mindbench.evaluate.bpb', return_value=stat), \
                     patch('mindbench.evaluate.reply_metrics', return_value=stat), \
                     patch('mindbench.evaluate.recall', return_value={}), \
                     patch.object(round13, '_samples', return_value={'rows': []}):
                    run = Run(Path(root) / 'run', 'cpu', True, time.monotonic() + 30)
                    result = round13.train(run, Path(root), lambda *a: None)
                self.assertTrue((run.out / 'historical-total.pt').is_file())
                self.assertEqual(result['language']['comparison_final']['chat_tokens'], chat_tokens)
                self.assertEqual(result['language']['comparison_final']['continuation_tokens'],
                                 max(0, chat_tokens - 512))
                self.assertEqual(result['training']['tron']['stage_mix']['chat_tokens'], 512)

class OutputTests(unittest.TestCase):
    def test_report_preserves_invalid_generated_bytes_as_escapes(self):
        from bench3.round13 import _atomic_write_text
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'report.md'
            _atomic_write_text(path, 'sample: ' + chr(0xdc9b))
            self.assertEqual(path.read_text(), r'sample: \udc9b')
