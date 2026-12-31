import unittest

import torch

from slate.data import unpack
from slate.experiments import grid, modelName, packCost
from slate.planar import SlateV4
from slate.train import buildModel


class RoundSevenTests(unittest.TestCase):
    def testSameTape(self):
        configs = grid("tiny")
        x, y, layout = unpack(([12, 13, 14, 15]*12, [24, 24], 48), 4, "cpu")
        candidates = []
        for arm in ("fixed", "transformerLiteral"):
            model = buildModel(modelName(arm), configs[arm], "cpu", False)
            out, _, _, stats = model(x, layout=layout)
            candidates.append(stats["candidate"])
            self.assertTrue((stats["candidate"] >= 0).any())
            self.assertEqual(model.copy.bias.item(), -3.)
            selected = model(x, layout=layout, targets=y, targetOnly=True)[0]
            torch.testing.assert_close(selected, out.gather(1, y[:, None]).flatten())
            first, state = model(x[:11])[:2]
            rest = model(x[11:24], state)[0]
            torch.testing.assert_close(torch.cat((first, rest)), out[:24])
            torch.testing.assert_close(out[24:], out[:24])
        torch.testing.assert_close(*candidates)

    def testLossKnockouts(self):
        configs = grid("tiny")
        self.assertFalse(configs["fixedNoTape"].literal)
        for index, term in enumerate(("Next", "Ahead", "Balance", "Budget")):
            cfg = configs["fixedNo"+term]
            self.assertEqual(cfg.loss, "fixed")
            expected = list(configs["fixed"].weights)
            expected[index] = 0.
            self.assertEqual(cfg.weights, tuple(expected))

    def testRouteMemory(self):
        model = SlateV4(grid("tiny")["pulseResonance"])
        plane = model.planes[0]
        with torch.no_grad():
            plane.router.weight.zero_()  # route zero only
            state = model.newState()
            state["traces"].normal_()
            before = state["traces"].clone()
            _, state, _, _ = model(torch.arange(9), state)
            self.assertEqual(state["traces"].shape, (1, 4, 10))
            torch.testing.assert_close(state["traces"][:, 1:], before[:, 1:])
            self.assertFalse(torch.equal(state["traces"][:, 0], before[:, 0]))

    def testRouteObjective(self):
        x, y, layout = unpack((list(range(41)), [12, 29], 41), 4, "cpu")
        for base, arm in (("pulseBlocks", "pulseFixed"), ("pulseResonance", "pulseResonantFixed")):
            cfg = grid("proxy")[arm]
            self.assertLessEqual(packCost(arm, cfg, 2048), 130_000_000*2048)
            ce = SlateV4(grid("tiny")[base])
            model = SlateV4(grid("tiny")[arm])
            model.load_state_dict(ce.state_dict())
            out, _, aux, stats = model(x, targets=y, layout=layout, targetOnly=True, deferLoss=True)
            torch.testing.assert_close(out, ce(x, targets=y, layout=layout, targetOnly=True)[0])
            loss = aux.backward(-out.mean(), 1., stats)
            self.assertGreater(loss.item(), 0.)
            self.assertAlmostEqual(stats["nextWeight"].item(), .12)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
