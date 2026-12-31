import unittest

import numpy as np
import torch
from torch.nn import functional as F

from bench3.events17 import batch, capacity, stream
from bench3.round18 import capacity_metrics, paired_plan
from tron3.event18 import SIZES, VOCABS, Transformer, Tron, fields


class Round18(unittest.TestCase):
    def test_plan(self):
        for size in SIZES:
            with torch.device("meta"):
                a, b = Tron(size), Transformer(size)
            counts = [sum(p.numel() for p in m.parameters()) for m in (a, b)]
            self.assertEqual(*counts)
            self.assertLess(abs(counts[0] / size - 1), 0.005)
            for arm in ("tron", "transformer", "short", "single"):
                target, plan = paired_plan(size, arm)
                self.assertEqual(len(plan), 1200)
                model = b if arm == "transformer" else a
                cost = sum(c * model.cost(n, q) for c, n, q, v in plan)
                self.assertTrue(0 <= target - cost < 0.00003 * target)
                if arm == "short":
                    self.assertEqual({n for _, n, _, _ in plan}, {8})
                else:
                    self.assertEqual(
                        {v for _, n, _, v in plan if n == 1001},
                        set(VOCABS if arm != "single" else [16384]),
                    )

    def test_bf16(self):
        for model in (Tron(400000), Transformer(400000), Transformer(16000000)):
            x, q, y = batch(np.random.default_rng(8), 16384, 2, 13, 4, "cpu")
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = model(x, q)
                self.assertEqual(logits.dtype, torch.bfloat16)
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
                if isinstance(model, Tron):
                    torch.testing.assert_close(model.ask(model.feed(x), q), logits)
                    loss = loss + F.binary_cross_entropy_with_logits(
                        model.gate, torch.tensor([1.0, 1.0, 0.0])
                    )
            loss.backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))
            self.assertGreater(
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                ),
                0,
            )

    @torch.no_grad()
    def test_bank(self):
        m = Tron(400000)
        m.gate[2] = -1
        for v in VOCABS:
            x, d, q, c, _, _ = stream(43, v, 2, 4100, "cpu")
            s = m.feed(x)
            self.assertEqual(s.numel() * s.element_size() // 2, 98304)
            before = m.ask(s, q)
            m.feed(d, s)
            torch.testing.assert_close(m.ask(s, q), before)
            null = c.clone()
            null.scatter_(-1, (c[..., :8] >= 16).long().argmax(-1, keepdim=True) + 5, 2)
            old = s.clone()
            m.feed(null, s)
            self.assertTrue(s.equal(old))
            s[:, 0].bitwise_not_()
            torch.testing.assert_close(m.ask(s, q), before)
            m.feed(c, s)
            torch.testing.assert_close(m.ask(s, q), m(c, q))
            torch.testing.assert_close(m.ask(s, q), m(torch.cat([x, d, c], 1), q))

    def test_capacity(self):
        m = Tron(400000)
        x, _, _ = capacity(4, 16384, 1, 1024, "cpu")
        self.assertEqual(m.address(*fields(x)).unique().numel(), 1024)
        m.rows = 256
        result = capacity_metrics(m, x, m.feed(x))
        self.assertLessEqual(result["ceiling"], 0.125 + 0.875 / 4)
        self.assertEqual(result["state_bytes"], 1536)

    def test_report_and_resume(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from bench3.report18 import report
        from bench3.round18 import run

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            for seed in (18, 118, 218):
                rows = [
                    {
                        "arm": "tron",
                        "seed": seed,
                        "size": 400000,
                        "vocab": 16384,
                        "smoke": True,
                        "gap": 0,
                        "accuracy": seed / 250,
                    }
                ]
                path = out / f"400000-mixed-tron-{seed}.jsonl"
                path.write_text(json.dumps(rows[0]) + "\n")
                path.with_suffix(".pt").touch()
                with patch("bench3.round18.train", side_effect=AssertionError):
                    run(out, 400000, "tron", seed, True, True)
            report(out)
            self.assertIn("±", (out / "REPORT_R18.md").read_text())
            summary = json.loads((out / "summary.jsonl").read_text())
            self.assertAlmostEqual(summary["ci95_half_width"], 4.302653 * 0.4 / 3**0.5)
