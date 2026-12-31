import unittest

import torch

from slate.pulse import checkPulse, paddedRows, pulseLinear


class PulseTests(unittest.TestCase):
    def testProxy(self):
        checkPulse("cpu")

    def testSelectedRows(self):
        routes = torch.tensor([3, 0, 2, 3, 1, 0, 1, 3])
        x = torch.randn(7, len(routes), dtype=torch.double).t().requires_grad_()
        weight = torch.randn(4, 7, 5, dtype=torch.double).transpose(1, 2).requires_grad_()
        expected = torch.stack([weight[group] @ row for row, group in zip(x, routes)])
        grad = torch.randn_like(expected)
        adjoints = torch.autograd.grad(expected, (x, weight), grad)
        for fast in (True, False):
            out = pulseLinear(x, weight, routes, fast)
            torch.testing.assert_close(out, expected)
            torch.testing.assert_close(torch.autograd.grad(out, (x, weight), grad), adjoints)

    def testInactiveGradients(self):
        for routes in (torch.tensor([2, 0, 2]), torch.empty(0, dtype=torch.long)):
            x = torch.ones(len(routes), 7, requires_grad=True)
            weight = torch.ones(4, 5, 7, requires_grad=True)
            out = pulseLinear(x, weight, routes)
            self.assertEqual(out.shape, (len(routes), 5))
            out.sum().backward()
            torch.testing.assert_close(x.grad, torch.full_like(x, 5))
            counts = routes.bincount(minlength=4).float()
            torch.testing.assert_close(weight.grad, counts[:, None, None].expand_as(weight))

    def testPaddedRows(self):
        # Maximize over all partitions into four counts by dynamic programming.
        limits = [32 * ((n + 31) // 32) for n in range(170)]
        best = limits
        for _ in range(3):
            best = [max(best[n - k] + limits[k] for k in range(n + 1)) for n in range(len(limits))]
        self.assertEqual([paddedRows(n) for n in range(len(best))], best)

    def testInvalidRoutes(self):
        for routes in (torch.tensor([-1]), torch.tensor([4]), torch.tensor([1.]), torch.tensor([[1]])):
            with self.assertRaises(ValueError):
                pulseLinear(torch.ones(1, 2), torch.ones(4, 3, 2), routes)
