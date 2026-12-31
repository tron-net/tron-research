import unittest

import numpy as np
import torch

from bench3.events16 import TEST, TRAIN, capacity, stream, train_batch
from bench3.round16 import cost
from tron3.event16 import SIZES, Control, Tron, features


class Remember(unittest.TestCase):
    def test_split_and_targets(self):
        x, _, c, q, y, z = stream(7, 2, 100, "cpu")
        self.assertTrue(np.isin(features(q)[1], TEST).all())
        self.assertTrue((y != z).all())
        self.assertTrue(torch.equal(features(q)[1], features(c)[1]))
        x, q, y = train_batch(np.random.default_rng(42), 256, "cpu")
        self.assertTrue(np.isin(features(x)[1], TRAIN).all())
        self.assertTrue(np.isin(features(q)[1], TRAIN).all())
        for i, row in enumerate(x):
            last = row[(features(row)[1] == features(q[i])[1])][-1]
            offset = int(last[0] < 16)
            label = int(last[offset + 3 + int(last[offset + 5])])
            self.assertEqual(int(y[i]), label ^ int(last[offset] == 18))
        x, _, _ = capacity(7, 1, "cpu")
        self.assertEqual(len(features(x)[1].unique()), 128)

    @torch.no_grad()
    def test_order_and_freeze(self):
        m = Tron(SIZES[0]).requires_grad_(False)
        before = [p.clone() for p in m.parameters()]
        x, d, c, q, _, _ = stream(5, 1, 515, "cpu")
        history = torch.cat((x, d, c), 1)
        state = m.feed(history)
        torch.testing.assert_close(m.ask(state, q), m(history, q), atol=1e-5, rtol=1e-5)
        split = m.feed(c, m.feed(d, m.feed(x)))
        torch.testing.assert_close(state, split)
        self.assertFalse(m.feed(x, cut="off").any())
        for p, old in zip(m.parameters(), before):
            self.assertTrue(torch.equal(p, old))

    def test_mixed_interference(self):
        fixed = stream(1, 1, 1000, "cpu")
        mixed = stream(1, 1, 1000, "cpu", mixed=True)
        for i in (0, 2, 3, 4, 5):
            self.assertTrue(torch.equal(fixed[i], mixed[i]))
        target = features(mixed[3])[1]
        keys = features(mixed[1])[1]
        self.assertFalse((keys == target).any())
        for n in (32, 64, 128):
            self.assertTrue((keys % n == target % n).any())
            self.assertFalse((features(fixed[1])[1] % n == target % n).any())

    def test_matching(self):
        for size in SIZES:
            for m in [
                Tron(size),
                Control(size, "gru"),
                Control(size, "window"),
                Control(size, "full"),
            ]:
                self.assertLess(
                    abs(sum(p.numel() for p in m.parameters()) / size - 1), 0.005
                )
                budget = size * 24 * 40 * 640
                self.assertLess(
                    abs(round(budget / cost(m)) * cost(m) / budget - 1), 0.0001
                )

    @torch.no_grad()
    def test_context(self):
        x, d, _, q, _, _ = stream(6, 1, 10, "cpu")
        full = Control(SIZES[0], "full")
        win = Control(SIZES[0], "window")
        win.load_state_dict(full.state_dict())
        torch.testing.assert_close(full(x, q), win(x, q))
        self.assertEqual(full.feed(d, x).size(1), 18)
        self.assertTrue(torch.equal(win.feed(d, x), d[:, -8:]))
