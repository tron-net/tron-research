import unittest

import torch

from slate.data import unpack
from slate.experiments import grid, packCost
from slate.train import buildModel


class RecentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)

    def testUniqueConditionalLikelihood(self):
        from slate.objective import recentLoss
        ids = torch.tensor([3, 5, 3, 1, 2, 1, 4, 5])
        targets = torch.tensor([5, 5, 3, 3, 2, 4, 5, 1])
        pos = torch.tensor([0, 1, 2, 0, 1, 2, 3, 4])
        logits = torch.randn(8, 7, dtype=torch.double, requires_grad=True)
        for positions in (pos, None):
            actual, rate = recentLoss(logits, ids, targets, positions, 3)
            terms = []
            for t, label in enumerate(targets.tolist()):
                start = max(t-2, 0 if positions is None else t-positions[t].item())
                choices = sorted(set(ids[start:t+1].tolist()))
                if label in choices:
                    terms.append(-logits[t, choices].log_softmax(0)[choices.index(label)])
            expected = sum(terms)/len(ids)
            self.assertEqual(rate, len(terms)/len(ids))
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(torch.autograd.grad(actual, logits), torch.autograd.grad(expected, logits))

    def testOnlyTrainingChanges(self):
        arms = grid("tiny")
        self.assertIn("delayRecent", arms)
        model = buildModel("v4", arms["delayRecent"], "cpu", False)
        ce = buildModel("v4", arms["delay"], "cpu", False)
        ce.load_state_dict(model.state_dict())
        self.assertGreater(packCost("delayRecent", model.config, 128), packCost("delay", ce.config, 128))
        ids, targets, layout = unpack(([1, 2, 1, 2, 1]*5, [1, 24], 25), 4, "cpu")
        scores, _, aux, stats = model(ids, targets=targets, layout=layout, targetOnly=True, deferLoss=True)
        torch.testing.assert_close(scores, ce(ids, targets=targets, layout=layout, targetOnly=True)[0])
        torch.testing.assert_close(aux, stats["recent"]*model.config.recentWeight)
        self.assertGreater(aux, 0)
        self.assertGreater(torch.autograd.grad(aux, model.readout.weight)[0].norm(), 0)
        with torch.no_grad():
            full, _, loss, _ = model(ids, targets=targets, layout=layout)
            torch.testing.assert_close(scores, full.gather(1, targets[:, None]).flatten())
            self.assertEqual(loss, 0)
