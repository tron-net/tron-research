import tempfile
import unittest

import torch

from slate.data import unpack
from slate.experiments import grid, packCost, projectionCost, verifyCost
from slate.multiplier import run
from slate.planar import SlateV4, eventModes


class RoundSixTests(unittest.TestCase):
    def testTrainingTiles(self):
        cfg = grid("proxy")["pulseBlocks"]
        tokens = 2048
        planned = packCost(cfg.mode, cfg, tokens)
        self.assertLessEqual(planned, 143_000_000*tokens)
        # 1, 1, 1, 2045 is a worst-case partition. Balanced groups waste no rows.
        base = tokens*cfg.layers
        exact = packCost(cfg.mode, cfg, tokens, base)
        self.assertEqual(planned-exact, 96*cfg.layers*2*3*4*768*512)
        rows = base + 32
        metrics = dict(totalTokens=tokens, totalProjectionRows=rows,
                       totalProjectionFlops=projectionCost(cfg, rows),
                       totalFlops=packCost(cfg.mode, cfg, tokens, rows))
        self.assertEqual(verifyCost(cfg.mode, cfg, metrics, planned), metrics["totalFlops"])
        metrics["totalProjectionFlops"] //= 3
        with self.assertRaises(RuntimeError):
            verifyCost(cfg.mode, cfg, metrics, planned)

    @torch.no_grad()
    def testStreamingAndPacked(self):
        torch.manual_seed(231)
        ids, _, layout = unpack((list(range(57)), [19, 38], 57), 4, "cpu")
        for name in eventModes:
            model = SlateV4(grid("tiny")[name])
            packed = model(ids, layout=layout)[0]
            torch.testing.assert_close(packed[19:], model(ids[19:])[0])
            prefix, state = model(ids[:7])[:2]
            rest = model(ids[7:], state)[0]
            torch.testing.assert_close(torch.cat((prefix, rest)), model(ids)[0])

    def testFastRows(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = run(["--tiny", "--preset", "fast", "--controls", "transformer",
                          "--arms", *eventModes, "--tokens", "256", "512", "--rates", ".003",
                          "--evalPacks", "2", "--out", tmp, "--discardWeights"])
            for name in eventModes:
                cfg = grid("tiny")[name]
                rows = [row for row in report["rows"].values() if row["arm"] == name]
                self.assertEqual(len(rows), 3)
                for row in rows:
                    self.assertEqual(row["totalProjectionRows"], cfg.layers*row["totalTokens"])
                    self.assertEqual(row["totalFlops"], row["plannedFlops"])
