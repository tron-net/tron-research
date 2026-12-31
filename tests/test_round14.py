import unittest
import copy

import torch

from bench3.episodes14 import make, training_pair
from bench3.meta14 import episodic_loss
from bench3.mind14 import exact
from mind.filters import Codec
from tron3.model import Settings
from tron3.reader import Reader, Profiles


class Round14Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_episodes_shift_and_gap(self):
        codec = Codec()
        for kind in ('recall', 'correction', 'rule', 'composition', 'aba'):
            a = make(codec, [65, 66, 67], seed=9, kind=kind, facts=4, gap=0)
            b = make(codec, [65, 66, 67], seed=9, kind=kind, facts=4, gap=64)
            self.assertEqual(len(b.prompt) - len(a.prompt), 64)
            self.assertEqual(a.target, b.target)
            x, y = training_pair(b)
            self.assertEqual(len(x), len(y))
            self.assertEqual(y[-len(b.target):], b.target)
            self.assertTrue(all(v == -100 for v in y[:-len(b.target)]))
        long_gap = make(codec, [65, 66, 67], seed=9, gap=8192, facts=64)
        no_gap = make(codec, [65, 66, 67], seed=9, gap=0, facts=64)
        self.assertEqual(len(long_gap.prompt) - len(no_gap.prompt), 8192)

    def test_memory_cross_chunk_gradient(self):
        torch.manual_seed(11)
        m = Reader(Settings(vocab=257, width=32, layers=2, context=64))
        x = torch.randint(257, (20, 1))
        _, state = m(x[:10])
        state[1][-1].retain_grad()
        scores, _ = m(x[10:], state)
        scores[-1].square().mean().backward()
        self.assertGreater(state[1][-1].grad.abs().sum().item(), 0)
        self.assertGreater(m.columns.encode.weight.grad.abs().sum().item(), 0)

    def test_answer_objective_reaches_early_memory_write(self):
        torch.manual_seed(13)
        m = Reader(Settings(vocab=257, width=32, layers=2, context=64))
        x = torch.randint(257, (32, 1))
        labels = torch.full_like(x, -100)
        labels[-1] = 42
        saved = []
        encoded = []
        def encoded_first(_module, _args, output):
            if not encoded:
                output.retain_grad()
                encoded.append(output)
        encoding_hook = m.columns.encode.register_forward_hook(encoded_first)
        def remember(_module, _args, output):
            if not saved:
                bank = output[1][-1]
                bank.retain_grad()
                saved.append(bank)
        hook = m.columns.register_forward_hook(remember)
        try:
            loss, _ = episodic_loss(m, x, labels, chunk=8)
            loss.backward()
        finally:
            hook.remove()
            encoding_hook.remove()
        self.assertGreater(saved[0].grad.abs().sum().item(), 0)
        self.assertGreater(encoded[0].grad.abs().sum().item(), 0)

    def test_selected_head_matches_full_and_preserves_state(self):
        torch.manual_seed(14)
        m = Reader(Settings(vocab=257, width=32, layers=2, context=64))
        x = torch.randint(257, (12, 2))
        positions = torch.tensor([0, 5, 18, 23])
        full, full_state = m(x)
        selected, selected_state = m(x, score_positions=positions)
        torch.testing.assert_close(selected, full.flatten(0, 1)[positions])
        for actual, expected in zip(selected_state[1], full_state[1]):
            torch.testing.assert_close(actual, expected)
        empty, _ = m(x, score_positions=torch.empty(0, dtype=torch.long))
        self.assertEqual(empty.shape, (0, 257))

    def test_selected_head_preserves_objective_and_gradients(self):
        torch.manual_seed(15)
        fast = Reader(Settings(vocab=257, width=32, layers=2, context=64))
        full = copy.deepcopy(fast)
        full.supports_score_positions = False
        x = torch.randint(257, (16, 2))
        labels = torch.full_like(x, -100)
        labels[-3:] = torch.tensor([[8, -100], [9, 7], [256, 256]])
        fast_loss, _ = episodic_loss(fast, x, labels, chunk=4)
        full_loss, _ = episodic_loss(full, x, labels, chunk=4)
        torch.testing.assert_close(fast_loss, full_loss)
        fast_loss.backward()
        full_loss.backward()
        for (name, p), (_, q) in zip(fast.named_parameters(), full.named_parameters()):
            if p.grad is not None or q.grad is not None:
                self.assertIsNotNone(p.grad, name)
                self.assertIsNotNone(q.grad, name)
                torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=2e-6, msg=name)

    def test_probe_scores_stop_and_never_passes_labels(self):
        from types import SimpleNamespace
        from torch import nn
        class Constant(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(257, 1)
                self.cfg = SimpleNamespace(context=8)
            def forward(self, ids, state=None):
                logits = torch.zeros(*ids.shape, 257)
                logits[..., 65] = 1
                return logits, None
        model = Constant()
        episode = SimpleNamespace(prompt=[1] * 10, target=[65, 65])
        self.assertTrue(exact(model, episode, chunk=4))
        episode.target = [65, 256]
        self.assertFalse(exact(model, episode, chunk=4))

    def test_sessions_are_isolated_and_forget(self):
        torch.manual_seed(12)
        m = Reader(Settings(vocab=257, width=32, layers=2, context=64)).eval()
        profiles = Profiles(m)
        a = torch.randint(257, (12, 1))
        b = torch.randint(257, (12, 1))
        q = torch.randint(257, (6, 1))
        profiles.feed('a', a)
        profiles.feed('b', b)
        actual = profiles.feed('a', q)
        with torch.inference_mode():
            _, state = m(a)
            expected, _ = m(q, state)
        torch.testing.assert_close(actual, expected)
        profiles.forget('a')
        reset = profiles.feed('a', q)
        with torch.inference_mode():
            fresh, _ = m(q)
        torch.testing.assert_close(reset, fresh)


if __name__ == '__main__':
    unittest.main()
