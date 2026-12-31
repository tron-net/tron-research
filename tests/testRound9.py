import unittest

import torch

from slate.columns import MemoryColumns, recall
from slate.data import unpack
from slate.experiments import grid, packCost
from slate.logic import settle
from slate.planar import SlateV4


class RoundNineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)

    def testReciprocalMinima(self):
        anchor = torch.randn(19, 4, 8, requires_grad=True)
        bonds = torch.rand(19, 3, 8)

        def energy(state):
            return ((state-anchor).square().sum() +
                    (bonds*state.diff(dim=1).square()).sum())

        first, second = settle(anchor, bonds, 1), settle(anchor, bonds)
        self.assertLess(energy(first), energy(anchor))
        self.assertLess(energy(second), energy(first))
        for source, target in ((0, 3), (3, 0)):
            grad, = torch.autograd.grad(second[:, target].sum(), anchor, retain_graph=True)
            self.assertTrue((grad[:, source] > 0).all())

    def testColumnOwnersAndAdjoints(self):
        keys = torch.randint(5, (71, 4))
        values = torch.randn(71, 4, 8, requires_grad=True)
        reads, _ = recall(keys, values, True)
        expected = [torch.zeros_like(values) for _ in reads]
        slots = {}
        for i, row in enumerate(keys.tolist()):
            for h, key in enumerate(row):
                history = slots.setdefault((h, key), [])
                for j, owner in enumerate(history[-2:][::-1]):
                    expected[j][i, h] = values[owner, h]
                history.append(i)
        for (actual, _), ref in zip(reads, expected):
            torch.testing.assert_close(actual, ref)
            grad = torch.randn_like(ref)
            torch.testing.assert_close(torch.autograd.grad(actual, values, grad),
                                       torch.autograd.grad(ref, values, grad))

    @torch.no_grad()
    def testStreamingAndCausality(self):
        ids, _, layout = unpack(([7, 3, 7, 8, 7, 7, 6]*14, [35, 63], 98), 4, "cpu")
        for name in ("logicStack", "memColumns"):
            model = SlateV4(grid("tiny")[name])
            full = model(ids, layout=layout)[0]
            state = None
            parts = []
            for chunk in ids[35:].split([1, 5, 1, 9, 47]):
                out, state, _, _ = model(chunk, state)
                parts.append(out)
            torch.testing.assert_close(full[35:], torch.cat(parts))
            if name == "memColumns":
                self.assertLessEqual(len(state["columns"][0]), 16)
            changed = ids.clone()
            changed[48:] = 11
            torch.testing.assert_close(full[:48], model(changed, layout=layout)[0][:48])
            changed = ids.clone()
            changed[1:35] = 11
            torch.testing.assert_close(full[35:], model(changed, layout=layout)[0][35:])

    @torch.no_grad()
    def testCompactionAfterSaturation(self):
        module = MemoryColumns(grid("tiny")["memColumns"])
        context = torch.randn(515, 32)
        lexical = torch.randn_like(context)
        # Include ties, adjacent repeats and heads with different occupancies.
        lexical[:, :8] = 0
        lexical[200:210] = lexical[199]
        reference, _ = module(context, lexical, None, None)
        carry = None
        outputs = []
        for x, ids in zip(context.split(13), lexical.split(13)):
            output, carry = module(x, ids, None, carry)
            self.assertLessEqual(len(carry[0]), 16)
            outputs.append(output)
        torch.testing.assert_close(reference, torch.cat(outputs))

    def testProxyCosts(self):
        configs = grid("proxy")
        for name in ("logicStack", "memColumns"):
            cost = packCost(name, configs[name], 2048)
            self.assertGreater(cost, packCost("fixed", configs["fixed"], 2048))
            self.assertLess(cost, packCost("transformer", configs["transformer"], 2048))
