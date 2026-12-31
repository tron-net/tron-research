import unittest

import torch

from prototype.flux import FluxLayer
from slate.model import Slate, Plane, sizes
from slate.ledger import ledger


class SlateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.config = sizes["tiny"]
        self.model = Slate(self.config)
        self.ids = torch.randint(0, 100, (93,))
        self.ids[39:63] = self.ids[:24]

    def testGroupedMatchesOracle(self):
        layer = self.model.planes[1]
        self.assertIsInstance(layer, Plane)
        x = torch.randn(37, self.config.width)
        start = torch.randn(6, self.config.width)
        expected, carry = FluxLayer.forward(layer, x[None], start[None])
        actual, end, *_ = layer(x, start)
        torch.testing.assert_close(actual, expected[0])
        torch.testing.assert_close(end, carry[0])

    @torch.no_grad()
    def testNoLookaheadAndNormalized(self):
        changed = self.ids.clone()
        changed[48:] = 7
        full = self.model(self.ids)[0]
        other = self.model(changed)[0]
        torch.testing.assert_close(full[:48], other[:48])
        torch.testing.assert_close(full.exp().sum(-1), torch.ones(len(full)))

    @torch.no_grad()
    def testParallelStreamingAndWrap(self):
        ids = self.ids.repeat(4)
        full, end, _, stats = self.model(ids)
        self.assertGreater(stats["semanticHits"], 0)
        for length in (1, 7, 31):
            state, outputs = None, []
            for tile in ids.split(length):
                output, state, *_ = self.model(tile, state)
                outputs.append(output)
                size = sum(v.untyped_storage().nbytes() for v in state.values()
                           if isinstance(v, torch.Tensor))
                self.assertEqual(size, ledger(self.config)["stateBytes"])
            torch.testing.assert_close(torch.cat(outputs), full, atol=2e-5, rtol=1e-5)
            for key in end:
                torch.testing.assert_close(state[key], end[key], atol=1e-3, rtol=1e-4)

    def testAllParametersLearn(self):
        out, _, aux, stats = self.model(self.ids[:-1], targets=self.ids[1:])
        (torch.nn.functional.nll_loss(out, self.ids[1:]) + aux).backward()
        for name, weight in self.model.named_parameters():
            self.assertIsNotNone(weight.grad, name)
            self.assertTrue(torch.isfinite(weight.grad).all(), name)
            self.assertGreater(weight.grad.norm().item(), 0, name)
        self.assertLess(stats["energy"], 0)

    def testAutocastColumnPrecision(self):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out, state, aux, _ = self.model(self.ids[:-1], targets=self.ids[1:])
            objective = torch.nn.functional.nll_loss(out, self.ids[1:]) + aux
        objective.backward()
        self.assertEqual(state["values"].dtype, torch.float16)
        self.assertEqual(state["traces"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(self.model.semantic.payload.grad).all())

    def testCopyAndReset(self):
        state = self.model.newState()
        literal = self.model.literal
        literal(torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9]), state)
        self.assertEqual(literal(torch.tensor([1, 2, 3, 4]), state)[-1], 5)
        state["banks"].fill_(-1)
        self.assertEqual(literal(torch.tensor([5]), state)[0], 6)
        self.assertEqual(literal(torch.tensor([99]), state)[0], -1)
        state["valid"].fill_(True)
        self.model.newDocument(state)
        self.assertTrue(state["valid"].all())
        self.assertEqual(literal(torch.tensor([1, 2, 3, 4]), state)[-1], -1)
        self.assertFalse(self.model.newState()["valid"].any())

    @torch.no_grad()
    def testSemanticAliasAndReadBeforeWrite(self):
        state = self.model.newState()
        column = self.model.semantic
        # Force all queries and writes to collide.
        column.key.zero_()
        column.query.zero_()
        source = torch.ones(self.config.stride, self.config.width)
        output, _, hits, accepted = column(source, source, self.ids[:len(source)], state)
        self.assertEqual(hits, 0)
        torch.testing.assert_close(output, source)
        query = torch.stack((-source[0], source[0]))
        result, _, hits, accepted = column(query, query, self.ids[:2], state)
        self.assertEqual(hits, 1)
        self.assertEqual(accepted, .5)
        torch.testing.assert_close(result[0], query[0])
        self.assertGreater((result[1]-query[1]).norm(), 0)

    def testCounts(self):
        for config in sizes.values():
            with torch.device("meta"):
                model = Slate(config)
                state = model.newState()
            self.assertEqual(sum(p.numel() for p in model.parameters()), ledger(config)["params"])
            self.assertEqual(sum(v.numel()*v.element_size() for v in state.values()
                                 if torch.is_tensor(v)), ledger(config)["stateBytes"])
