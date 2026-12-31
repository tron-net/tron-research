import unittest

import torch
from torch.nn import functional as fn

from slate.experiments import grid, packCost
from slate.model import scoreTargets
from slate.planar import claspRead
from slate.pulse import pulseOrder


class RoundEightTests(unittest.TestCase):
    def testClaspAdjoints(self):
        torch.manual_seed(814)
        reset = torch.arange(81) % 35 == 7
        for dtype in (torch.float32, torch.bfloat16):
            drive = torch.randn(81, 4*16).to(dtype).requires_grad_()
            initial = torch.randn(16, requires_grad=True)
            upstream = torch.randn(81, 16)
            for mask in (None, reset):
                result, carry = claspRead(drive, initial, mask)
                state = initial
                reads = []
                for index, row in enumerate(drive.float()):
                    if mask is not None and mask[index]:
                        state = torch.zeros_like(state)
                    left, right, value, read = row.chunk(4)
                    reads.append(fn.silu(read)*state)
                    state = torch.where((left > 0) & (right > 0),
                                        value*left.sigmoid()*right.sigmoid(), state)
                oracle = torch.stack(reads)
                torch.testing.assert_close(result, oracle)
                torch.testing.assert_close(carry, state)
                self.assertFalse(carry.requires_grad)
                inputs = (drive, initial)
                torch.testing.assert_close(torch.autograd.grad(result, inputs, upstream),
                                           torch.autograd.grad(oracle, inputs, upstream))

    def testSilentHoldAndReset(self):
        drive = torch.ones(64, 4)
        drive[1:, 0] = -1
        out, _ = claspRead(drive, torch.zeros(1), None)
        self.assertGreater(out[1].item(), 0.)
        torch.testing.assert_close(out[1:], out[1].expand(63, 1))
        out, carry = claspRead(drive, torch.zeros(1), torch.arange(64) == 42)
        self.assertEqual(out[42:].count_nonzero().item()+carry.count_nonzero().item(), 0)

    def testProjectionBudget(self):
        configs = grid("proxy")
        cost = packCost("pulseClasp", configs["pulseClasp"], 2048)
        base = packCost("pulseBlocks", configs["pulseBlocks"], 2048)
        self.assertEqual(cost-base, 2048*(30*512*64 + 3*(6*512+18*64)))
        self.assertLessEqual(cost, 120_000_000*2048)

    def testRouteOrderAndWinnerElision(self):
        order, bounds = pulseOrder(torch.tensor([2, 0, 2, 3, 2]))
        self.assertEqual(order.tolist(), [1, 0, 2, 4, 3])
        self.assertEqual(bounds.tolist(), [0, 1, 1, 4, 5])
        logits = torch.randn(5, 9, requires_grad=True)
        gate = torch.randn(5, 1, requires_grad=True)
        args = logits, torch.arange(5), gate, torch.tensor([-1, 1, 3, 3, 8])
        full, winner = scoreTargets(*args)
        result, missing = scoreTargets(*args, needWinner=False)
        self.assertIsNone(missing)
        self.assertIsNotNone(winner)
        torch.testing.assert_close(result, full)
        torch.testing.assert_close(torch.autograd.grad(result.sum(), (logits, gate)),
                                   torch.autograd.grad(full.sum(), (logits, gate)))
