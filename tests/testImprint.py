import unittest

import torch

from slate.data import unpack
from slate.experiments import grid, modelName
from slate.train import buildModel


class ImprintTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(67)
        torch.set_num_threads(1)

    def testMassAndResets(self):
        from slate.imprint import Imprint
        head = Imprint(3, "uniform", 4)
        ids = torch.tensor([256, 3, 3, 5, 8, 1, 256, 2])
        pos = torch.tensor([0, 1, 2, 3, 4, 5, 0, 1])
        logP = torch.full((8, 10), .1).log()
        features = torch.zeros(8, 3, requires_grad=True)
        scores, _, _ = head(logP, ids, features, None, pos, None)
        expected = logP.exp()
        mix = torch.sigmoid(torch.tensor(-3.))
        for t in range(len(ids)):
            past = ids[max(0, t-3, t-pos[t].item()+1):t+1]
            if len(past):
                expected[t] = (1-mix)*expected[t] + mix*past.bincount(minlength=10)/len(past)
        torch.testing.assert_close(scores.exp(), expected)
        self.assertTrue(torch.isfinite(torch.autograd.grad(scores.sum(), features)[0]).all())

    def testChunksAndScoring(self):
        ids, targets, layout = unpack(([3, 2, 7, 4, 3]*12, [1, 2, 57], 60), 4, "cpu")
        for arm in ("uniform", "rhythm", "imprint", "imprintSelf", "imprintNoTape", "imprintDelay",
                    "localImprint", "mambaImprint"):
            model = buildModel(modelName(arm), grid("tiny")[arm], "cpu", False)
            torch.nn.init.normal_(model.imprint.project.weight, std=.2)
            results = []
            for targetOnly in (False, True):
                model.zero_grad()
                scores, _, _, _ = model(ids, targets=targets, targetOnly=targetOnly, layout=layout)
                if not targetOnly:
                    full = scores.detach()
                    torch.testing.assert_close(full.exp().sum(1), torch.ones(len(ids)))
                    scores = scores.gather(1, targets[:, None]).flatten()
                (-scores.mean()).backward()
                results.append((scores, [p.grad for p in model.parameters()]))
            torch.testing.assert_close(*results, atol=2e-6, rtol=2e-5)
            for param in model.imprint.parameters():
                self.assertGreater(param.grad.norm(), 0)
            with torch.no_grad():
                torch.testing.assert_close(full, model(ids, layout=layout, targets=targets.roll(1))[0])
                state, start = None, 3
                for chunk in ids[3:].split([1, 5, 30, 21]):
                    out, state, _, _ = model(chunk, state)
                    torch.testing.assert_close(out, full[start:start+len(chunk)], atol=2e-5, rtol=2e-5)
                    start += len(chunk)
                last = model(ids[3:], lastOnly=True)[0]
                torch.testing.assert_close(last, full[-1:], atol=2e-5, rtol=2e-5)
                changed = ids.clone()
                changed[29:] = 11
                torch.testing.assert_close(full[:29], model(changed, layout=layout)[0][:29])

    @torch.no_grad()
    def testImprint256K(self):
        model = buildModel("v4", grid("tiny")["imprint"], "cpu", False)
        state = model.newState()
        def storage():
            return sum(v.untyped_storage().nbytes() for v in state.values() if torch.is_tensor(v))
        initial = storage()
        for _ in range(512):
            ids = torch.randint(256, (512,))
            last, state, _, _ = model(ids, state, lastOnly=True)
            self.assertEqual(storage(), initial)
            self.assertTrue(torch.isfinite(last).all())
        self.assertEqual(state["position"], 262144)
        torch.testing.assert_close(state["recentIds"], ids[-15:])

    def testNoGradientAcrossDocuments(self):
        from slate.imprint import Imprint
        head = Imprint(3, "imprint", 4)
        torch.nn.init.normal_(head.project.weight)
        ids = torch.tensor([3, 4, 1, 2, 3, 1])
        features = torch.randn(6, 3, requires_grad=True)
        out, _, _ = head(torch.randn(6, 8).log_softmax(-1), ids, features, None, torch.arange(6)%3, None)
        grad, = torch.autograd.grad(out[5, 2], features)
        self.assertEqual(grad[:3].count_nonzero(), 0)
        self.assertGreater(grad[3:5].norm(), 0)
