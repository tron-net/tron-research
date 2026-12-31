import unittest
from unittest.mock import patch

import torch

from slate import kernels
from slate.fields import transmit
from slate.preflight import checkFields, preflight


class FieldTests(unittest.TestCase):
    def testOracle(self):
        torch.set_num_threads(1)
        # Dense oracle for a rectangular plane; include corners and overlapping edges.
        for mode in ("diffuse", "transport", "dual", "isolated"):
            z = torch.randn(2, 6, 3, dtype=torch.double, requires_grad=True)
            sites = torch.tensor([[0, 1, 2], [3, 4, 5]])
            pulse = torch.rand(2, 3, dtype=torch.double, requires_grad=True)
            gain = torch.rand_like(pulse, requires_grad=True)
            adjacency = z.new_zeros(6, 6)
            for i in range(6):
                for j in range(6):
                    if abs(i//3-j//3)+abs(i%3-j%3) == 1 and mode != "isolated":
                        adjacency[j, i] = -.25 if mode == "transport" and j < i else .25
            p = z.new_zeros(2, 6).scatter(1, sites, pulse)
            g = z.new_zeros(2, 6).scatter(1, sites, gain)
            expected = p[..., None]*z.tanh() + adjacency @ (g[..., None]*z.tanh())
            with patch.object(kernels, "triton", None):
                actual = transmit(z, sites, pulse, gain, 2, 3, mode)
            torch.testing.assert_close(expected, actual)
            grad = torch.randn_like(z)
            for left, right in zip(*(torch.autograd.grad(x, (z, pulse, gain), grad, allow_unused=True)
                                     for x in (expected, actual))):
                torch.testing.assert_close(left, right if right is not None else torch.zeros_like(left))

    def testCpuPreflight(self):
        result = preflight("cpu")
        self.assertFalse(result["triton"])
        self.assertGreaterEqual(result["cases"], 42)
        self.assertTrue(torch.isfinite(torch.tensor(result["delayNll"])))
        self.assertTrue(torch.isfinite(torch.tensor(result["imprintNll"])))

    def testDelayFallback(self):
        from slate.fields import delayMix
        context = torch.randn(43, 14)[:, ::2]
        taps = torch.randn(10, 7)
        pos = torch.arange(66)[::2] % 11
        expected = delayMix(context, taps, pos, fast=False)
        with patch.object(kernels, "triton", None):
            torch.testing.assert_close(delayMix(context, taps, pos, fast=True), expected)

    @unittest.skipUnless(torch.cuda.is_available() and kernels.triton is not None, "CUDA Triton required")
    def testTriton(self):
        self.assertGreater(checkFields("cuda"), 0)
        self.assertTrue(preflight("cuda")["triton"])
