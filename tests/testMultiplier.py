import tempfile
import unittest

import torch

from slate.experiments import modelName, packCost
from slate.multiplier import crossings, endpoints, ladder, run, selectRecipe
from slate.train import buildModel, makeOptimizer


class MultiplierTests(unittest.TestCase):
    def testBracket(self):
        seen = []

        def trial(rate, decay):
            seen.append(rate)
            return dict(rate=rate, decay=decay, bpb=abs(rate-.01))

        recipe = selectRecipe(trial, [.001, .003, .006, .01], [.1], True)
        self.assertEqual(recipe["rate"], .01)
        self.assertFalse(recipe["boundary"])
        self.assertIn(.02, seen)
        self.assertTrue(selectRecipe(trial, [.003], [.1], False)["boundary"])

    def testConfirmStopsBeforeTestOnBoundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "boundary"):
                run(["--tiny", "--preset", "confirm", "--arms", "fixedNoTape",
                     "--controls", "transformerLiteral", "--out", tmp, "--rates", ".003",
                     "--tokens", "256", "512", "--evalPacks", "2", "--discardWeights"])
            import json
            from pathlib import Path
            rows = json.loads((Path(tmp)/"summary.json").read_text())["rows"]
            self.assertTrue(rows and all(row["split"] == "dev" for row in rows.values()))

    def testEndpointRounding(self):
        records = [([1]*8, [8], 8)]*6
        self.assertEqual(endpoints(records, [8, 17, 39]), {8: 1, 17: 2, 39: 4})
        for budgets in ([7], [8, 9], [48]):
            with self.assertRaises(ValueError):
                endpoints(records, budgets)

    def testJointCrossing(self):
        def point(bpb, flops, seconds):
            return dict(bpb=bpb, budget=flops, totalFlops=flops, totalSeconds=seconds)

        reference = [point(3, 12, 8), point(3.1, 16, 15), point(2, 24, 19)]
        candidate = [point(2.9, 3, 4), point(2.5, 7, 2)]
        a, b, c = crossings(reference, candidate)
        self.assertEqual((a["flops"], a["wall"]), (4, 2))
        self.assertFalse(a["threeX"])
        self.assertEqual(b["flops"], 4)
        self.assertFalse(c["reached"])
        self.assertNotIn("wall", c)

    def testLadder(self):
        costs = []
        with torch.device("meta"):
            for rung in (1, 2, 3):
                configs = ladder("proxy", ["transformer", "bandImprint", "bankBare", "fixed", "duet"], rung)
                counts = []
                for arm, cfg in configs.items():
                    model = buildModel(modelName(arm), cfg, "meta", False)
                    counts.append(sum(p.numel() for p in model.parameters()))
                    if arm == "transformer":
                        self.assertEqual(len(model.blocks), 4*rung)
                        costs.append(packCost(arm, cfg, 2048))
                self.assertLess(max(counts), 1.02*min(counts))
        self.assertLess(costs[0], costs[1])
        self.assertEqual(costs[2]-costs[1], costs[1]-costs[0])

    def testFast(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = run(["--tiny", "--preset", "fast", "--arms", "duet", "--out", tmp,
                          "--tokens", "256", "512", "768", "--evalPacks", "2"])
            self.assertGreaterEqual(len(report["rows"]), 24)
            self.assertTrue({.006, .01} <= {r["rate"] for r in report["rows"].values()})
            for row in report["rows"].values():
                if row["split"] == "dev":
                    self.assertEqual(row["budget"], 256)
                else:
                    self.assertEqual(row["rate"], report["recipes"][row["arm"]+"-256"]["rate"])

    def testSelectionAndResume(self):
        optimizer = makeOptimizer(torch.nn.Linear(3, 2), False, .05)
        self.assertEqual([g["weight_decay"] for g in optimizer.param_groups], [.05, 0.])
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--tiny", "--discardWeights", "--out", tmp, "--arms", "bankBare", "--controls", "transformer",
                    "--tokens", "256", "512", "--evalPacks", "2", "--rates", ".003", ".012",
                    "--decays", "0", ".1", "--seeds", "23", "29", "31"]
            report = run(args)
            self.assertEqual(len(report["rows"]), 28)
            self.assertEqual(len(report["comparisons"]), 3)
            self.assertEqual([p["seeds"] for p in report["paired"]["transformer:bankBare"]], [3, 3])
            for row in report["rows"].values():
                self.assertLessEqual(row["totalTokens"], row["budget"])
                if row["seed"] == 17:
                    self.assertEqual(row["split"], "dev")
                else:
                    self.assertEqual(row["split"], "test")
                    best = min((r for r in report["rows"].values() if r["split"] == "dev"
                                and r["arm"] == row["arm"] and r["budget"] == row["budget"]),
                               key=lambda r: r["bpb"])
                    self.assertEqual((row["rate"], row["decay"]), (best["rate"], best["decay"]))
            self.assertEqual(report, run(args))
            with self.assertRaises(ValueError):
                run(args+["--evalPacks", "3"])
