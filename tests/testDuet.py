import tempfile
import unittest
from pathlib import Path

import torch

from slate.experiments import grid
from slate.duet import duetRead
from slate.preflight import checkDuet
from slate.planar import SlateV4
from slate.screen import prepare


class DuetTests(unittest.TestCase):
    def testStack(self):
        configs = grid("tiny")
        stack = SlateV4(configs["duetStack"])
        self.assertEqual(len(stack.planes), 2)
        self.assertEqual(sum(p.numel() for p in stack.parameters()),
                         sum(p.numel() for p in SlateV4(configs["duetPrior"]).parameters()))
        self.assertEqual(grid("proxy")["duetStack"].layers, 12)

    def testAdjoints(self):
        checkDuet("cpu")
        for mode in ("duet", "duetLinear", "duetPrior"):
            drive = torch.randn(41, 21, requires_grad=True)
            start = torch.randn(2, 7, requires_grad=True)
            pos = torch.arange(41) % 19
            results = []
            for fast in (True, False):
                out, carry = duetRead(drive, start, pos, mode, fast)
                grad = torch.autograd.grad(out[19:].sum(), (drive, start))
                self.assertEqual(grad[0][:19].abs().sum(), 0)
                self.assertEqual(grad[1].abs().sum(), 0)
                results.append((out, carry, grad))
            torch.testing.assert_close(*results)

    def testSerialOracle(self):
        for mode in ("duet", "duetLinear", "duetPrior"):
            drive = torch.randn(67, 15, requires_grad=True)
            start = torch.randn(2, 5, requires_grad=True)
            pos = (torch.arange(67)+2) % 33
            out, carry = duetRead(drive, start, pos, mode, False)
            near, far = start
            outputs = []
            for step, row in zip(pos, drive):
                if step == 0:
                    near, far = torch.zeros_like(start)
                v, k, q = row.chunk(3)
                before = torch.lerp(far, near, q.sigmoid())
                near = torch.lerp(near, v, (1+k).sigmoid())
                far = torch.lerp(far, v, (-3-k).sigmoid())
                read = before if mode == "duetPrior" else torch.lerp(far, near, q.sigmoid())
                outputs.append(read+v*torch.nn.functional.silu(q) if mode == "duet" else read)
            expected = torch.stack(outputs)
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(carry, torch.stack((near, far)))
            grad = torch.randn_like(out)
            torch.testing.assert_close(torch.autograd.grad(out, (drive, start), grad),
                                       torch.autograd.grad(expected, (drive, start), grad))

    def testLong(self):
        with tempfile.TemporaryDirectory() as folder:
            _, splits = prepare(Path(folder), True, 128, 8, 4, "longRemap")
        gaps = set()
        for records in splits.values():
            for ids, lengths, _ in records:
                self.assertEqual(sum(lengths), len(ids))
                for clause in bytes(ids).split(b";")[:-1]:
                    gap = clause[2:-3]
                    self.assertTrue(24 <= len(gap) <= 48 and set(gap) <= set(b"0123"))
                    gaps.add(len(gap))
        self.assertGreater(len(gaps), 5)

    def testStream(self):
        self.assertIn("duet", grid("tiny"))
        ids = torch.arange(71)
        for arm in ("duet", "duetLinear", "duetPrior", "duetPriorCopy"):
            model = SlateV4(grid("tiny")[arm])
            full = model(ids)[0]
            prefix, state = model(ids[:13])[:2]
            self.assertEqual(state["traces"].shape, (1, 2, 46))
            suffix = model(ids[13:], state)[0]
            torch.testing.assert_close(full, torch.cat((prefix, suffix)))
            model.zero_grad()
            signal = torch.randn(71, 32, requires_grad=True)
            result = model.planes[0](signal, state["traces"][0], torch.arange(71))[0]
            result[-1].sum().backward()
            self.assertGreater(signal.grad[0].abs().sum().item(), 0)
