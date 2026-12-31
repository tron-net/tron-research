import math
import unittest
from dataclasses import replace

import torch

from slate.controls import Control
from slate.model import Slate, sizes


class LearningTests(unittest.TestCase):
    def testNeutralReadout(self):
        torch.set_num_threads(1)
        cfg = replace(sizes["tiny"], width=256, shore=32, vocab=4096)
        for name in ("slate", "transformer", "mamba"):
            torch.manual_seed(17)
            model = Slate(cfg) if name == "slate" else Control(name, cfg)
            ids = torch.arange(65)
            with torch.no_grad():
                scores = model(ids[:-1])[0]
            loss = -scores[range(64), ids[1:]].mean().item()
            self.assertAlmostEqual(loss, math.log(cfg.vocab), delta=.25)
            self.assertLess(scores[range(64), ids[:-1]].exp().mean(), .005)

    def testComponentsAndInterventions(self):
        torch.manual_seed(17)
        cfg = sizes["tiny"]
        ids = torch.arange(8).repeat(6)
        model = Slate(cfg)
        _, _, aux, stats = model(ids[:-1], targets=ids[1:])
        parts = ("routeBalance", "queryBalance", "keyBalance", "alignment",
                 "reconstruction", "confidenceLoss", "futureLoss")
        torch.testing.assert_close(aux, sum(stats[key] for key in parts))
        self.assertGreater(stats["literalHits"], 0)
        off = Slate(replace(cfg, literal=False, semantic=False, auxScale=0.))
        _, _, aux, stats = off(ids[:-1], targets=ids[1:])
        self.assertEqual(aux, 0)
        self.assertEqual(stats["literalHits"] + stats["semanticHits"], 0)

    def testSanityRejectsLegacy(self):
        from slate.diagnose import checkInitial
        cfg = replace(sizes["tiny"], width=256, shore=32, vocab=4096)
        checkInitial(cfg)
        with self.assertRaisesRegex(ValueError, "initial LM"):
            checkInitial(replace(cfg, readout=False))
