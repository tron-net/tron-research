import math
import unittest
from dataclasses import replace

import torch

from slate.data import unpack
from slate.model import sizes
from slate.train import buildModel
from slate.planar import fieldConfig, selectSites
from slate.objective import fieldLoss, lossTerms


class PlanarTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.cfg = fieldConfig("tiny")

    def testVariants(self):
        first = [3, 4, 5, 6, 7] * 3
        second = [3, 4, 5, 6, 8] * 2
        x, y, layout = unpack((first+second, [15, 10], 25), 4, "cpu")
        for mode in ("diffuse", "transport", "dual", "event"):
            for activation in ("topk", "threshold"):
                cfg = replace(self.cfg, mode=mode, activation=activation)
                model = buildModel("v4", cfg, "cpu", False)
                out, state, _, stats = model(x, layout=layout)
                self.assertIsNone(state)
                self.assertEqual(stats["candidate"][15:20].tolist(), [-1]*5)
                isolated = model(x[15:])[0]
                torch.testing.assert_close(out[15:], isolated)
                carry = None
                parts = []
                for chunk in x[:15].split(3):
                    piece, carry, _, _ = model(chunk, carry)
                    parts.append(piece)
                torch.testing.assert_close(out[:15], torch.cat(parts))
                changed = x.clone()
                changed[7:] = 12
                torch.testing.assert_close(out[:7], model(changed, layout=layout)[0][:7])
                selected, _, aux, logs = model(x, targets=y, layout=layout, targetOnly=True)
                torch.testing.assert_close(selected, out.gather(1, y[:, None]).flatten())
                self.assertTrue(torch.isfinite(aux))
                self.assertIn("nextCos", logs)
                (aux-selected.mean()).backward()
                for param in model.parameters():
                    self.assertTrue(torch.isfinite(param.grad).all())
                for plane in model.planes:
                    for param in (plane.charge, plane.strength, plane.lag[0].weight):
                        self.assertGreater(param.grad.norm().item(), 0.)
                with self.assertRaises(ValueError):
                    model(x, carry, layout=layout)

    def testMasks(self):
        scores = torch.tensor([[1., 1., 1., -1.], [-2., -2., -2., -2.]])
        for k in (1, 4):
            sites, pulse, gain = selectSites(scores, scores+1, replace(self.cfg, k=k))
            self.assertEqual(sites[0].tolist(), list(range(k)))
            self.assertTrue((pulse > gain).all() and (gain > 0).all())
        cfg = replace(self.cfg, k=3, activation="threshold", threshold=0.)
        sites, pulse, gain = selectSites(scores, scores, cfg)
        self.assertEqual(torch.count_nonzero(gain[1]), 0)
        self.assertEqual(torch.count_nonzero(pulse[0]), 3)
        with self.assertRaises(ValueError):
            replace(self.cfg, k=5)
        with self.assertRaises(ValueError):
            replace(self.cfg, rows=3)

    def testEventClockFreezesWithoutEmission(self):
        model = buildModel("v4", replace(self.cfg, mode="event", activation="threshold",
                                          threshold=100.), "cpu", False)
        state = model.newState()
        old = torch.rand_like(state["traces"])
        state["traces"] = old
        _, new, _, stats = model(torch.arange(5), state)
        torch.testing.assert_close(old, new["traces"])
        self.assertEqual(stats["routing"].sum(), 0.)

    @torch.no_grad()
    def testBoundedStream256K(self):
        model = buildModel("v4", self.cfg, "cpu", False).eval()
        state = model.newState()

        def storage():
            return sum(x.untyped_storage().nbytes() for x in state.values() if torch.is_tensor(x))

        size = storage()
        for _ in range(512):
            out, state, _, _ = model(torch.randint(256, (512,)), state, lastOnly=True)
        self.assertEqual(state["position"], 262144)
        self.assertEqual(size, storage())
        self.assertTrue(torch.isfinite(out).all())

    def testPackedGradientsStopAtReset(self):
        ids, _, layout = unpack(([1, 2, 3, 4, 5, 6], [3, 3], 6), 4, "cpu")
        for mode in ("diffuse", "dual", "transport", "event"):
            model = buildModel("v4", replace(self.cfg, mode=mode), "cpu", False)
            x = model.lexicon[ids].detach().requires_grad_()
            state = model.newState()
            y = model.planes[0](x, state["lag"][0], state["traces"][0], layout.pos == 0)[0]
            grad, = torch.autograd.grad(y[3:].sum(), x)
            self.assertEqual(torch.count_nonzero(grad[:3]), 0)

    def testInitialAndTargetIndependence(self):
        model = buildModel("v4", self.cfg, "cpu", False)
        ids = torch.randint(256, (129,))
        out, state, _, _ = model(ids[:-1], targets=ids[1:])
        other, otherState, _, _ = model(ids[:-1], targets=ids[1:].roll(1))
        torch.testing.assert_close(out, other)
        torch.testing.assert_close(state, otherState)
        self.assertLess(abs(torch.nn.functional.nll_loss(out, ids[1:]).item()-math.log(320)), .25)
        with torch.device("meta"):
            for size in ("tiny", "proxy"):
                def count(name, cfg):
                    return sum(p.numel() for p in buildModel(name, cfg, "meta", False).parameters())
                total = count("v4", fieldConfig(size))
                for control in ("transformer", "mamba"):
                    self.assertLess(abs(total/count(control, sizes[size])-1), .02)

    def testLoss(self):
        s = torch.randn(5, 4, requires_grad=True)
        y = torch.arange(5)
        reset = torch.tensor([True, True, False, False, True])
        terms = lossTerms(s, y, reset, self.cfg)
        expected = torch.nn.functional.cross_entropy(s[1:3], y[2:4])
        torch.testing.assert_close(terms["ahead"], expected)
        self.assertEqual(lossTerms(s, y, ~torch.zeros_like(reset), self.cfg)["ahead"], 0)
        for sign in (-1, 1):
            lm = sign*terms["next"]
            aux, logs = fieldLoss(s, y, reset, lm, self.cfg)
            self.assertEqual(logs["nextWeight"] > 0, sign > 0)
            grad, = torch.autograd.grad(aux, s, retain_graph=True)
            base, = torch.autograd.grad(lm, s, retain_graph=True)
            self.assertLessEqual(grad.norm(), self.cfg.beta*base.norm()+1e-6)
            self.assertGreaterEqual((grad*base).sum(), -1e-7)
            torch.testing.assert_close(aux, sum(logs[key+"Weighted"] for key in terms))
        cfg = replace(self.cfg, loss="fixed", weights=(.2, 0., 0., 0.))
        aux, _ = fieldLoss(s, y, reset, lm, cfg)
        torch.testing.assert_close(aux, .2*terms["next"])
        self.assertEqual(fieldLoss(s, y, reset, lm, replace(cfg, loss="ce"))[0], 0)

    def testOnePassMatchesExplicitObjective(self):
        x, y, layout = unpack(([3, 7, 5, 3, 9]*7, [17, 18], 35), 4, "cpu")
        for mode in ("fixed", "adaptive"):
            model = buildModel("v4", replace(self.cfg, loss=mode), "cpu", False)
            results = []
            for deferred in (False, True):
                model.zero_grad()
                logP, _, aux, stats = model(x, targets=y, targetOnly=True, layout=layout,
                                             deferLoss=deferred)
                if deferred:
                    aux = aux.backward(-logP.mean(), .37, stats)
                else:
                    ((aux-logP.mean())*.37).backward()
                results.append((aux.detach(), stats, [p.grad for p in model.parameters()]))
            torch.testing.assert_close(*results, atol=2e-6, rtol=2e-5)
