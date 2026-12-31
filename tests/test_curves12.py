import unittest
from types import SimpleNamespace

import torch

from mind.filters import Codec
from mind.model import Config, Transformer, TronChat
from mindbench.curves12 import prepare, rows, run


class Curves(unittest.TestCase):
    def test_cycle(self):
        tape, held, info = prepare(SimpleNamespace(toy=True), "python", Codec(), 1024)
        n = info["source_tokens_used"]
        self.assertTrue(torch.equal(tape[:n], tape[n:2*n]))
        self.assertNotIn(held[0], bytes(i for i in tape.tolist() if i < 256))

    def test_crossing(self):
        def point(x, seed=11):
            return dict(seed=seed, tron=dict(bpb=x), transformer=dict(bpb=1.))
        scores = rows("web", {1: [point(.9), point(.8, 29)], 2: [point(1.1)]})
        self.assertAlmostEqual(scores[0]["tron"], .85)
        self.assertIn("lead changed", scores[1]["notes"])

    def test_run(self):
        torch.set_num_threads(1)
        cfg = Config(width=32, layers=2, context=32)
        saved, results = {}, {}
        ctx = SimpleNamespace(toy=True, device="cpu",
                              pair=lambda s: (TronChat(cfg), Transformer(cfg), Codec()),
                              progress=lambda *args: None, match=lambda *args: {},
                              emit=lambda key, r, info: results.update({key: info}),
                              save=lambda key, model, step: saved.update({key: step}))
        run(ctx)
        self.assertEqual(len(saved), 8)
        for domain in ("web", "python"):
            points = results[f"curves_{domain}"]["points"]
            self.assertEqual(len(points[64]), 2)
            self.assertEqual(points[256][0]["steps"], 4)
            self.assertEqual(points[256][0]["tron"]["bytes"], points[256][0]["transformer"]["bytes"])
