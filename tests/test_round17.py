import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from bench3.events17 import batch, capacity, split, stream
from bench3.report17 import estimate, report
from bench3.round17 import GAPS, paired_plan, run
from tron3.event17 import SIZES, VOCABS, Transformer, Tron, features


class Round17(unittest.TestCase):
    def test_bf16_training(self):
        # CUDA autocast sets cumprod's output dtype. CPU autocast leaves it alone.
        cumprod = torch.Tensor.cumprod

        def cuda_cumprod(x, dim, **kwargs):
            kwargs.setdefault("dtype", torch.float32)
            return cumprod(x, dim, **kwargs)

        def saturate_gate(module, inputs, output):
            # Force a zero keep factor to exercise cumprod's masked backward.
            value, gate = output.chunk(2, -1)
            return torch.cat((value, gate + 20), -1)

        for vocab in VOCABS:
            for cls, queries in ((Tron, 1), (Transformer, 4)):
                with self.subTest(vocab=vocab, arm=cls.__name__):
                    model = cls(SIZES[0], vocab)
                    opt = torch.optim.AdamW(model.parameters())
                    rng = np.random.default_rng(17)
                    for step in range(2):
                        if step == 1 and isinstance(model, Tron):
                            model.encode.register_forward_hook(saturate_gate)
                        x, q, y = batch(rng, vocab, 4, 8, queries, "cpu")
                        opt.zero_grad(set_to_none=True)
                        with (
                            patch.object(torch.Tensor, "cumprod", cuda_cumprod),
                            torch.autocast("cpu", dtype=torch.bfloat16),
                        ):
                            logits = model(x, q)
                            self.assertEqual(logits.dtype, torch.bfloat16)
                            loss = torch.nn.functional.cross_entropy(
                                logits.flatten(0, 1), y.flatten()
                            )
                        self.assertTrue(torch.isfinite(loss))
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 1.0, error_if_nonfinite=True
                        )
                        opt.step()

    def test_budget(self):
        for vocab in VOCABS:
            rows = []
            for size in SIZES:
                budget, plans = paired_plan(size, vocab, False)
                with torch.device("meta"):
                    a, b = Tron(size, vocab), Transformer(size, vocab)
                rows.append(a.rows)
                params = [sum(p.numel() for p in m.parameters()) for m in (a, b)]
                self.assertEqual(*params)
                self.assertLess(abs(params[0] / size - 1), 0.005)
                self.assertTrue(
                    set(GAPS[1:]) <= {n - 1 for _, n, _ in plans["transformer"]}
                )
                for arm, m in (("tron", a), ("transformer", b)):
                    actual = sum(count * m.cost(n, q) for count, n, q in plans[arm])
                    self.assertTrue(0 <= budget - actual < budget * 0.00001)
            self.assertEqual(rows, [128, 256, 512, 1024, 2048])

    def test_targets(self):
        for vocab in VOCABS:
            x, q, y = batch(np.random.default_rng(123), vocab, 8, 101, 16, "cpu")
            k = features(x)[1]
            target = features(q)[1]
            self.assertTrue(np.isin(k, split(vocab, False)).all())
            self.assertTrue((target[0] == k[0, 0]).any())
            for i, row in enumerate(x):
                for key, answer in zip(target[i], y[i]):
                    last = row[k[i] == key][-1]
                    offset = int(last[0] < 16)
                    self.assertEqual(
                        answer,
                        int(last[offset + 3 + int(last[offset + 5])])
                        ^ int(last[offset] == 18),
                    )

    def test_stream(self):
        for vocab in VOCABS:
            x, d, q, c, y, z = stream(43, vocab, 6, 1000, "cpu")
            key = features(q)[1]
            self.assertTrue(np.isin(key, split(vocab, True)).all())
            self.assertFalse((features(d)[1] == key).any())
            for data in x, c:
                self.assertTrue(torch.equal(features(data)[1], key))
            self.assertTrue((y != z).all())
            n = min(vocab, 512)
            data = capacity(53, vocab, 1, n, "cpu")[0]
            self.assertEqual(features(data)[1].unique().numel(), n)

    @torch.no_grad()
    def test_full_causal_layer(self):
        m = Transformer(200000, 4096).eval()
        x, q, _ = batch(np.random.default_rng(3), 4096, 2, 19, 4, "cpu")
        actual = m(x, q)
        for i, item in enumerate(q.split(1, 1)):
            z = m.project(features(torch.cat((x, item), 1))[0])
            angle = torch.arange(-19, 1)[:, None] * 10000.0 ** (
                -torch.arange(m.width // 2) * 2 / m.width
            )
            z = z + 0.15 * torch.cat((angle.sin(), angle.cos()), -1)
            mask = torch.ones(20, 20, dtype=torch.bool).triu(1)
            expected = m.head(m.core(z, src_mask=mask)[:, -1])
            torch.testing.assert_close(expected, actual[:, i])

    @torch.no_grad()
    def test_bank(self):
        m = Tron(200000, 4096)
        x, q, _ = batch(np.random.default_rng(4), 4096, 3, 120, 1, "cpu")
        torch.testing.assert_close(m.ask(m.feed(x), q), m(x, q))

    def test_resume(self):
        self.assertIn("±", estimate([0.1, 0.2, 0.3]))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            args = (out, 200000, 256, "transformer", 17, "cpu", True, True)
            run(*args)
            with patch("bench3.round17.train", side_effect=AssertionError):
                run(*args)
            ckpt = torch.load(next(out.glob("*.pt")), weights_only=True)
            Transformer(200000, 256).load_state_dict(ckpt["weights"])
            report(out)
            self.assertIn("CPU smoke", (out / "REPORT_R17.md").read_text())
