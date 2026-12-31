import tempfile
import unittest
import torch
from tron3.model import Settings, Tron3, correct, SWITCHES
from tron3.chat import Profiles


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.x = torch.randint(32, (49, 2))
        self.m = Tron3(Settings(width=32, vocab=32, layers=2))

    def test_delta(self):
        k = torch.eye(2)[[0, 1, 0]][:, None]
        v = torch.eye(2)[[0, 1, 1]][:, None]
        h = correct(k, v, torch.ones(3, 1, 1), torch.zeros(1, 2, 2))
        torch.testing.assert_close(h[-1, 0, 0], v[-1, 0])
        self.assertTrue((h.norm(dim=-1) <= 1).all())
        self.assertGreater(h[-1, 0, 1, 1], 0.99)

    def test_causal(self):
        y, (_, s) = self.m(self.x)
        state = None
        parts = []
        for x in self.x.split(7):
            z, state = self.m(x, state)
            parts.append(z)
        torch.testing.assert_close(y, torch.cat(parts), atol=2e-5, rtol=2e-5)
        for key in ("slots", "slow", "plastic", "fast", "importance", "stamp"):
            self.assertGreater(s[key].abs().sum(), 0)
            self.assertFalse(s[key].requires_grad)
        y.square().mean().backward()
        for name, p in self.m.named_parameters():
            if p.grad is not None:
                self.assertTrue(p.grad.isfinite().all(), name)

    @torch.no_grad()
    def test_users(self):
        with tempfile.TemporaryDirectory() as root:
            db = Profiles(root)
            y, _ = self.m(self.x)
            for i, user in enumerate(("a", "../a")):
                db.save(user, self.m(self.x[:25, i : i + 1])[1])
            self.assertIsNone(db.load("b"))
            for i, user in enumerate(("a", "../a")):
                z, _ = self.m(self.x[25:, i : i + 1], db.load(user))
                torch.testing.assert_close(z[:, 0], y[25:, i], atol=2e-5, rtol=2e-5)
                db.delete(user)
                self.assertIsNone(db.load(user))

    def test_reward(self):
        r = torch.ones_like(self.x)
        a, _ = self.m(self.x, reward=r)
        b, _ = self.m(self.x, reward=-r)
        self.assertGreater((a - b).abs().max(), 0)
        for name in SWITCHES:
            setattr(self.m.cfg, name, False)
            self.m(self.x)[0].sum().backward()
            setattr(self.m.cfg, name, True)
