import unittest

import torch

from prototype.flux import FluxLayer, settle
from prototype.ledger import counts, layerCounts, sizes


class FluxTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.layer = FluxLayer(16, 4, 3, 4, 1).double()
        self.x = torch.randn(2, 17, 16, dtype=torch.float64)

    def testFutureCannotChangePrefix(self):
        altered = self.x.clone()
        altered[:, 7:] = torch.randn_like(altered[:, 7:]) * 10
        y, _ = self.layer(self.x)
        other, _ = self.layer(altered)
        torch.testing.assert_close(y[:, :7], other[:, :7], rtol=0, atol=0)
        self.assertFalse(torch.equal(y[:, 7:], other[:, 7:]))

    def testParallelMatchesChunksAndOnline(self):
        start = torch.rand(2, 6, 16, dtype=self.x.dtype)
        expected, last = self.layer(self.x, start)
        for chunkSize in (1, 2, 5, 16):
            state = start
            pieces = []
            for chunk in self.x.split(chunkSize, dim=1):
                if chunkSize == 1:
                    token, state = self.layer.step(chunk[:, 0], state)
                    pieces.append(token[:, None])
                else:
                    piece, state = self.layer(chunk, state)
                    pieces.append(piece)
            torch.testing.assert_close(torch.cat(pieces, 1), expected, rtol=1e-11, atol=1e-11)
            torch.testing.assert_close(state, last, rtol=1e-11, atol=1e-11)

    @torch.inference_mode()
    def testStateOwnsOnlyConstantStorage(self):
        layer = self.layer.float()
        for length in (1, 8, 31, 128):
            x = torch.randn(2, length, 16)
            y, state = layer(x)
            online = None
            for token in x.unbind(1):
                _, online = layer.step(token, online)
            for carry in (state, online):
                self.assertEqual(carry.untyped_storage().nbytes(), 2*6*16*4)
                self.assertLessEqual(carry.abs().max().item(), 1)
            self.assertEqual(y.numel(), 2*length*16)
            torch.testing.assert_close(state, online, atol=2e-6, rtol=2e-5)

    def testDepthDoesNotAgeMemory(self):
        first, state = self.layer(self.x, sweeps=1)
        deeper, other = self.layer(self.x, sweeps=4)
        torch.testing.assert_close(state, other, rtol=0, atol=0)
        self.assertGreater((first-deeper).abs().max().item(), 1e-6)

    def testFiniteNonzeroGradientsAndTemporalDependence(self):
        x = self.x.requires_grad_()
        y, _ = self.layer(x)
        y[:, -1].square().mean().backward()
        self.assertGreater(x.grad[:, 0].norm().item(), 0)
        for name, weight in self.layer.named_parameters():
            self.assertTrue(torch.isfinite(weight.grad).all(), name)
            self.assertGreater(weight.grad.norm().item(), 0, name)

    def testEnergyAgainstExplicitComplexMatrix(self):
        # Independent oracle, including the sign of the adjoint in the return path.
        a, b = torch.randn(2, 3, 4, 4, dtype=torch.float64)
        memory = torch.randn(3, 2, 4, dtype=torch.float64).tanh()
        field = torch.randn(3, 2, 4, 2, dtype=torch.float64)
        gain = torch.full((3, 1, 1), .7, dtype=torch.float64)
        j = .7 * torch.complex(a, b*(memory[:, 0, :, None]-memory[:, 1, None, :]))
        anchor = torch.view_as_complex(field)

        def normalize(z):
            return z/(.25**2+z.abs().square()).sqrt()

        def energy(left, right):
            work = (anchor[:, 0].conj()*left + anchor[:, 1].conj()*right
                    + left.conj()*(j @ right.unsqueeze(-1)).squeeze(-1)).real
            slack = (1-left.abs().square()).sqrt() + (1-right.abs().square()).sqrt()
            return -(work+.25*slack).sum(-1)

        left, right = normalize(anchor).unbind(1)
        for depth in range(1, 5):
            before = energy(left, right)
            left = normalize(anchor[:, 0]+(j @ right.unsqueeze(-1)).squeeze(-1))
            right = normalize(anchor[:, 1]+(j.mH @ left.unsqueeze(-1)).squeeze(-1))
            actual = settle(field, memory, a, b, gain, depth)
            torch.testing.assert_close(torch.view_as_complex(actual), torch.stack((left, right), 1))
            self.assertTrue((energy(left, right) <= before+1e-12).all())

    def testLedger(self):
        for name, total in zip(("proxy", "small", "large"), (45466113, 406520833, 2008811521)):
            shape = sizes[name]
            with torch.device("meta"):
                layer = FluxLayer(shape.width, shape.shore, shape.routes, shape.layers)
            self.assertEqual(sum(p.numel() for p in layer.parameters())*shape.layers,
                             sum(layerCounts(shape).values()))
            self.assertEqual(sum(counts(shape).values()), total)


if __name__ == "__main__":
    unittest.main()
