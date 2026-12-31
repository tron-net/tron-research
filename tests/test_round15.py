import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from bench3 import round15 as driver
from bench3.events15 import ARMS, TASKS, episodes, model_for


class Round15(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_history(self):
        for task in TASKS:
            x, y = episodes(task, 99, 16, "cpu", 30)
            self.assertTrue(torch.equal(x, episodes(task, 99, 16, "cpu", 30)[0]))
            self.assertFalse(x[-4:, :, 8:].any())
            keys = x[..., :8].argmax(-1)
            for b in range(16):
                self.assertEqual(len(set(keys[-4:, b].tolist())), 4)
                for q in range(4):
                    idx = (keys[:-4, b] == keys[q-4, b]).nonzero().flatten()
                    self.assertEqual(len(idx), 1 if task == "binding" else 3)
                    self.assertTrue(8 <= idx[-1] < 12)
                    obs = x[idx, b, 8:16].argmax(-1)
                    if task == "reversal":
                        obs ^= (x[idx, b, -1] < 0).long()
                    self.assertEqual(obs[-1], y[q, b])
                    if task == "reversal":
                        self.assertEqual(obs[0], obs[1])
                    else:
                        self.assertTrue((obs[:-1] != y[q, b]).all())

    def test_reversal_split(self):
        # A policy replaying only the earliest preference must fail every
        # switched decision and succeed on every stable one.
        def replay(x):
            old = x[:4, :, 8:10].argmax(-1) ^ (x[:4, :, -1] < 0).long()
            b = torch.arange(x.size(1))
            table = torch.zeros(x.size(1), 8, dtype=torch.long)
            table[b, x[:4, :, :8].argmax(-1)] = old
            selected = table[b, x[-4:, :, :8].argmax(-1)]
            return torch.nn.functional.one_hot(selected, 8).float(), None

        with patch.object(torch.nn.Identity, "forward", side_effect=replay):
            rows = list(driver.evaluate(torch.nn.Identity(), "reversal", 15,
                                        "gru", "cpu", True, False))
        self.assertEqual(sum(r["decisions"] for r in rows), 64)
        for r in rows:
            self.assertEqual(r["accuracy"], float(r["task"] == "stable"))

    def test_stream(self):
        m = model_for("tron")
        x, y = episodes("correction", 4, 4, "cpu", 128)
        x.requires_grad_()
        z, state = m(x)
        z[-4:].square().sum().backward()
        self.assertGreater(x.grad[8:12, :, 8:].abs().sum(), 0)
        with torch.no_grad():
            a, carry = m(x[:12])
            b, final = m(x[12:], carry)
            torch.testing.assert_close(z, torch.cat((a, b)))
            for first, last, expected in zip(carry, final, state):
                self.assertEqual(first.untyped_storage().nbytes(), last.untyped_storage().nbytes())
                torch.testing.assert_close(last, expected)
            torch.testing.assert_close(z[:, :1], m(x[:, :1])[0])
            self.assertFalse(torch.equal(z, m(x, cut="no_bank")[0]))

    def test_controls(self):
        x, _ = episodes("binding", 1, 4, "cpu", 128)
        alt = x.clone()
        alt[:-16] = 0
        for arm in ARMS:
            m = model_for(arm)
            n = sum(p.numel() for p in m.parameters())
            self.assertLess(abs(n / 12692 - 1), .002)
            cost = driver.cost(arm, n)
            target = 500 * driver.cost("tron", 12692)
            self.assertLess(abs(round(target / cost) * cost / target - 1), .002)
            a, b = m(x)[0], m(alt)[0]
            self.assertEqual(torch.equal(a[-4:], b[-4:]), arm == "window")
            future = x.clone()
            future[-1] = 0
            torch.testing.assert_close(a[:-1], m(future)[0][:-1])

    def test_crash_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "smoke"
            with patch.object(driver, "episodes", side_effect=[
                    episodes("binding", 1500000, 8, "cpu"), RuntimeError("interrupt")]):
                with self.assertRaisesRegex(RuntimeError, "interrupt"):
                    driver.run(out, smoke=True)
            self.assertEqual(torch.load(out / "latest.pt", weights_only=True)["step"], 1)
            with patch("builtins.print"):
                driver.run(out, smoke=True, resume=True)
            report = (out / "CAPABILITIES_R15.md").read_text()
            self.assertIn("reversal / 16", report)
            metrics = (out / "metrics.jsonl").read_bytes()
            rows = [json.loads(line) for line in metrics.splitlines()]
            self.assertEqual(sum(r.get("kind") == "budget" for r in rows), 45)
            self.assertEqual(sum("stats" in r for r in rows), 8)
            driver.run(out, smoke=True, resume=True)
            self.assertEqual(metrics, (out / "metrics.jsonl").read_bytes())
            with self.assertRaises(FileExistsError):
                driver.run(out, smoke=True)


if __name__ == "__main__":
    unittest.main()
