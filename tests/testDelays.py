import unittest

import torch

from slate.data import unpack
from slate.experiments import grid, modelName
from slate.train import buildModel


class DelayTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(93)

    def testImpulseAndAdjoint(self):
        from slate.fields import delayMix
        for length in (1, 3, 37):
            context = torch.randn(length+10, 7, dtype=torch.double, requires_grad=True)
            taps = torch.randn(10, 7, dtype=torch.double, requires_grad=True)
            for pos in (None, torch.arange(length) % 13):
                result = delayMix(context, taps, pos)
                expected = torch.stack([
                    sum((context[10+t-i]*taps[i-1] for i in range(1, 11)
                         if pos is None or i <= pos[t]), start=context[0]*0.)
                    for t in range(length)])
                torch.testing.assert_close(result, expected)
                grad = torch.randn_like(result)
                actual = torch.autograd.grad(result, (context, taps), grad)
                ref = torch.autograd.grad(expected, (context, taps), grad, allow_unused=True)
                torch.testing.assert_close(actual, (ref[0], torch.zeros_like(taps) if ref[1] is None else ref[1]))

    def testDelayCausalityAndCarry(self):
        ids, labels, layout = unpack((list(range(41)), [1, 2, 1, 37], 41), 4, "cpu")
        for arm in ("delay", "relay", "relaySelf", "relayNoCopy", "phase", "phaseImprint",
                    "bridge", "bridgeNeural", "broadDrive", "broadNoTape", "broadPlain",
                    "register", "registerBridge", "registerSoft"):
            cfg = grid("tiny")[arm]
            model = buildModel("v4", cfg, "cpu", False)
            full = model(ids, layout=layout)[0]
            other = model(ids, layout=layout, targets=labels.roll(1))[0]
            torch.testing.assert_close(full, other)
            selected = model(ids, layout=layout, targets=labels, targetOnly=True)[0]
            torch.testing.assert_close(selected, full.gather(1, labels[:, None]).flatten())
            state = model.newState()
            parts = []
            for chunk in ids[4:].split([1, 2, 21, 3, 10]):
                scores, state, _, _ = model(chunk, state)
                parts.append(scores)
                lag = state["lag"]
                self.assertFalse(lag.requires_grad)
                channels = cfg.hidden if cfg.phase else cfg.width
                self.assertEqual(lag.untyped_storage().nbytes(), 4*cfg.layers*cfg.taps*channels)
            torch.testing.assert_close(full[4:], torch.cat(parts))
            x = model.lexicon[ids].detach().requires_grad_()
            plane = model.planes[0]
            out = plane(x, state["lag"][0], state["traces"][0], layout.pos == 0)[0]
            last = 4+cfg.taps
            grad, weights = torch.autograd.grad(out[last].sum(), (x, plane.taps))
            self.assertEqual(torch.count_nonzero(grad[:4]), 0)
            self.assertEqual(torch.count_nonzero(grad[last+1:]), 0)
            self.assertGreater(grad[4].norm(), 0)
            self.assertTrue((weights.norm(dim=1) > 0).all())

    def testBridgeAndNeuralCost(self):
        from slate.experiments import packCost
        arms = grid("tiny")
        cfg = arms["bridgeNeural"]
        ids, labels, layout = unpack((list(range(17)), [3, 14], 17), 4, "cpu")
        model = buildModel("v4", cfg, "cpu", False)
        features = []
        handle = model.readout.register_forward_hook(lambda m, args, out: features.append(out))
        scores, _, aux, _ = model(ids, layout=layout, targets=labels, targetOnly=True)
        handle.remove()
        expected = torch.nn.functional.cross_entropy(features[0] @ model.lexicon.T, labels)
        torch.testing.assert_close(aux, expected*.25)
        (aux-scores.mean()).backward()
        self.assertGreater(model.planes[0].taps.grad.norm(), 0)
        cost = packCost("bridge", arms["bridge"], 17)
        self.assertEqual(packCost("bridgeNeural", cfg, 17)-cost, 170*cfg.vocab)
        self.assertEqual(cost-packCost("phaseImprint", arms["phaseImprint"], 17),
                         3*17*cfg.layers*cfg.hidden)

    def testRegisterWritesBeforeSelection(self):
        from slate.memory import rms
        cfg = grid("tiny")["register"]
        model = buildModel("v4", cfg, "cpu", False)
        plane = model.planes[0]
        x = torch.randn(7, cfg.width)
        state = model.newState()
        reset = torch.arange(7) == 3
        result = plane(x, state["lag"][0], state["traces"][0], reset)
        content, _, clock = plane.drive(rms(x)).chunk(3, -1)
        trace = torch.zeros(cfg.hidden)
        for value, rate, start in zip(content, (clock-1).sigmoid(), reset):
            trace = (0 if start else trace)*(1-rate) + value*rate
        torch.testing.assert_close(result[2][0], trace)

    def testTapScaleOnlyChangesInitialTaps(self):
        models = []
        for arm in ("broad", "broadZero", "broadSoft"):
            torch.manual_seed(912)
            models.append(buildModel("v4", grid("tiny")[arm], "cpu", False))
        base, zero, soft = [model.state_dict() for model in models]
        for key, tensor in base.items():
            torch.testing.assert_close(zero[key], tensor*0 if key.endswith("taps") else tensor)
            torch.testing.assert_close(soft[key], tensor*.25 if key.endswith("taps") else tensor)
        ids = torch.arange(24)
        models[1](ids)[0].sum().backward()
        self.assertGreater(models[1].planes[0].taps.grad.norm(), 0)

    def testPhaseOnlyDelaysContent(self):
        cfg = grid("tiny")["phase"]
        model = buildModel("v4", cfg, "cpu", False)
        plane = model.planes[0]
        state = model.newState()
        x = torch.randn(6, cfg.width)
        lag = state["lag"][0]
        _, carry, _, scores, _ = plane(x, lag, state["traces"][0], None)
        from slate.memory import rms
        raw = plane.drive(rms(x))[:, :cfg.hidden]
        torch.testing.assert_close(carry[-6:], raw)
        pulses = raw + torch.cat((lag, raw))[:-1].unfold(0, cfg.taps, 1).mul(plane.taps.flip(0).T).sum(-1)
        expected = (plane.charge*pulses.view(6, -1, plane.charge.size(1))).sum(-1)+plane.bias[0]
        torch.testing.assert_close(scores, expected)

    def testCompactState(self):
        ids, labels, layout = unpack((list(range(41)), [1, 3, 37], 41), 4, "cpu")
        for arm in ("bank", "bankPlain", "bankFast", "bankFade", "latch"):
            cfg = grid("tiny")[arm]
            model = buildModel("v4", cfg, "cpu", False)
            full = model(ids, layout=layout)[0]
            selected = model(ids, layout=layout, targets=labels, targetOnly=True)[0]
            torch.testing.assert_close(selected, full.gather(1, labels[:, None]).flatten())
            (-selected.mean()).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            state, parts = None, []
            for chunk in ids[4:].split([1, 2, 21, 3, 10]):
                scores, state, _, _ = model(chunk, state)
                parts.append(scores)
            torch.testing.assert_close(full[4:], torch.cat(parts))
            changed = ids.clone()
            changed[20:] = 1
            torch.testing.assert_close(full[:20], model(changed, layout=layout)[0][:20])

    def testGridMatchesParams(self):
        with torch.device("meta"):
            for size in ("tiny", "proxy"):
                counts = []
                for arm, cfg in grid(size).items():
                    model = buildModel(modelName(arm), cfg, "meta", False)
                    counts.append(sum(p.numel() for p in model.parameters()))
                self.assertLessEqual(max(counts), min(counts)*1.02)

    @torch.no_grad()
    def testRelayStream256K(self):
        model = buildModel("v4", grid("tiny")["relay"], "cpu", False)
        state = model.newState()

        def stateBytes():
            return sum(v.untyped_storage().nbytes() for v in state.values() if torch.is_tensor(v))

        initial = stateBytes()
        for _ in range(512):
            scores, state, _, _ = model(torch.randint(256, (512,)), state, lastOnly=True)
            self.assertTrue(torch.isfinite(scores).all())
            self.assertEqual(stateBytes(), initial)
        self.assertEqual(state["position"], 262144)
