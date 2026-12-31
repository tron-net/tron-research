import json
import tempfile
import time
import unittest
from pathlib import Path

import torch

from slate.screen import prepare, runScreen, measureHeld
from slate.experiments import grid, modelName, packCost, schedule
from slate.train import buildModel, train
from slate.data import unpack
from slate.controls import bandAttention, bandMask


class ScreenTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def testControlWindows(self):
        arms = grid("tiny")
        ids, _, layout = unpack((list(range(80)), [40, 40], 80), 4, "cpu")
        for name, heads, window in (("full", 1, 128), ("local", 4, 8)):
            self.assertIn(name, arms)
            model = buildModel(modelName(name), arms[name], "cpu", False)
            block = model.blocks[0]
            self.assertEqual((32//block.head, block.window), (heads, window))
            self.assertEqual(sum(p.numel() for p in model.parameters()), 17376)
            out = model(ids, layout=layout)[0]
            torch.testing.assert_close(out[40:], model(ids[40:])[0])
            changed = ids.clone()
            changed[40] = 12
            delta = model(changed, layout=layout)[0][49:] - out[49:]
            self.assertEqual(bool(delta.abs().max() > 1e-5), name == "full")
            self.assertEqual(packCost(name, arms[name], 80) - packCost("transformer", arms["transformer"], 80),
                             3*5*(heads-1)*80**2)

    def testBandedControlGradientsAndCost(self):
        arms = grid("tiny")
        for suffix in ("", "Imprint"):
            dense, band = "local"+suffix, "band"+suffix
            cfg = arms[band]
            oracle = buildModel(dense, cfg, "cpu", False)
            model = buildModel(band, cfg, "cpu", False)
            model.load_state_dict(oracle.state_dict())
            for lengths in ([1], [1, 5, 1, 31, 3, 28]):
                ids, y, layout = unpack((list(range(sum(lengths))), lengths, sum(lengths)), 4, "cpu")
                results = []
                for net in (oracle, model):
                    net.zero_grad()
                    scores = net(ids, layout=layout, targets=y, targetOnly=True)[0]
                    (-scores.mean()).backward()
                    results.append((scores, [p.grad for p in net.parameters()]))
                torch.testing.assert_close(*results, rtol=1e-4, atol=2e-6)
            self.assertEqual(packCost(dense, cfg, 80)-packCost(band, cfg, 80),
                             3*80*(80-8)*(4*32+5*4))
            self.assertEqual(packCost(band, cfg, 80), 2*packCost(band, cfg, 40))

    def testProxyBandPadding(self):
        pos = torch.arange(173) % 149
        tensors = [torch.randn(2, 173, 64, requires_grad=True) for _ in range(3)]
        age = torch.arange(173)[:, None]-torch.arange(173)
        allowed = (age >= 0) & (age < 128) & (age <= pos[:, None])
        ref = torch.nn.functional.scaled_dot_product_attention(*tensors, allowed)
        ref = ref.transpose(0, 1).reshape(173, -1)
        actual = bandAttention(*tensors, bandMask(pos, 128, 32))
        torch.testing.assert_close(actual, ref)
        grad = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad(actual, tensors, grad),
                                   torch.autograd.grad(ref, tensors, grad), atol=1e-5, rtol=1e-4)

    def testEchoIsGeneratedOnly(self):
        with tempfile.TemporaryDirectory() as tmp:
            codec, splits = prepare(Path(tmp), True, 128, 12, 8, fixture="echo")
            self.assertEqual(len(splits["dev"]), 8)
            for ids, lengths, size in splits["test"]:
                self.assertEqual(len(codec.decode(ids)), size)
                for doc in torch.tensor(ids).split(lengths):
                    for part in codec.decode(doc.tolist()).split(b";")[:-1]:
                        self.assertEqual(part[:2], part[-2:])
        with self.assertRaises(ValueError):
            prepare(Path("."), False, 128, 12, 8, fixture="echo")

    def testShiftHasNoDirectKeyCopies(self):
        with tempfile.TemporaryDirectory() as tmp:
            codec, splits = prepare(Path(tmp), True, 128, 10, 8, fixture="shift")
            for ids, _, _ in splits["test"]:
                for clause in codec.decode(ids).split(b";")[:-1]:
                    self.assertEqual(clause[4], clause[0]+13)
                    self.assertEqual(clause[5], clause[2]+13)

    def testRemapAnswerAccounting(self):
        class Dummy:
            def __call__(self, x, targets, **kwargs):
                return (-torch.log(torch.tensor(2.))*((targets >= 110).float()+1),)

        with tempfile.TemporaryDirectory() as tmp:
            codec, splits = prepare(Path(tmp), True, 128, 12, 8, fixture="remap")
        mapping = {}
        for ids, lengths, size in splits["test"]:
            self.assertEqual(len(ids), size)
            for clause in codec.decode(ids).split(b";")[:-1]:
                cues, answer = clause.split(b"=")
                self.assertEqual(len(answer), 2)
                for source, dest in zip(cues, answer):
                    self.assertEqual(mapping.setdefault(source, dest), dest)
        self.assertEqual(len(set(mapping.values())), 24)
        self.assertTrue(set(mapping).isdisjoint(mapping.values()))
        report = measureHeld(Dummy(), splits["test"], 4, "cpu", remap=True)
        self.assertEqual(report["answers"], 16*sum(len(r[1]) for r in splits["test"]))
        self.assertAlmostEqual(report["answerBpb"], 1.5)

    def testGridAndMatching(self):
        arms = grid("tiny")
        self.assertGreaterEqual(len(arms), 15)
        self.assertGreater(packCost("default", arms["default"], 128),
                           packCost("ce", arms["ce"], 128))
        self.assertGreater(packCost("transformer", arms["transformer"], 128),
                           2*packCost("transformer", arms["transformer"], 64))
        packs = [([3]*n, [n], n) for n in (100, 119, 128)]*100
        for name, cfg in arms.items():
            count, cost = schedule(name, cfg, packs, 2_000_000_000)
            self.assertGreater(count, 0)
            self.assertLessEqual(cost, 2_000_000_000)
            self.assertEqual(cost, sum(packCost(name, cfg, len(x)) for x, _, _ in packs[:count]))

    def testStudySelection(self):
        from slate.study import study
        with self.assertRaises(ValueError):
            study("grammar", ["ce"], [.01], [17])
        row, = study("grammar", ["full"], [.003, .01], [41], updates=2)
        self.assertEqual(row["lr"], min(row["dev"], key=row["dev"].get))
        self.assertEqual(list(row["test"]), [41])
        self.assertEqual(row["updates"], 2)
        self.assertGreater(row["test"][41], 0)

    def testHeldBytes(self):
        class Dummy:
            def __call__(self, x, **kwargs):
                return torch.full_like(x, -torch.log(torch.tensor(2.)).item(), dtype=torch.float), None, 999, {}
        report = measureHeld(Dummy(), [([1], [1], 2), ([2, 3], [2], 4)], 4, "cpu")
        self.assertAlmostEqual(report["bpb"], .5)

    def testSplitAndDeadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            codec, splits = prepare(path, True, 128, 10, 2)
            groups = []
            for records in splits.values():
                docs = set()
                for tokens, lengths, count in records:
                    self.assertLessEqual(len(tokens), 128)
                    self.assertEqual(len(codec.decode(tokens)), count)
                    for doc in torch.tensor(tokens).split(lengths):
                        docs.add(codec.decode(doc.tolist()))
                self.assertTrue(all(docs.isdisjoint(other) for other in groups))
                groups.append(docs)
            with self.assertRaises(TimeoutError):
                train("v4", path, codec, iter(splits["train"]), "tiny", 3, 1, 16, "cpu",
                      dict(packed=True, arm="default"), grid("tiny")["default"], deadline=time.monotonic()-1)
            self.assertEqual(torch.load(path/"v4.pt", weights_only=True)["step"], 0)
            _, metrics = train("v4", path, codec, iter(splits["train"]), "tiny", 3, 1, 16, "cpu",
                               dict(packed=True, arm="default"), grid("tiny")["default"], quiet=True)
            self.assertEqual(metrics["totalFlops"], sum(packCost("default", grid("tiny")["default"], len(ids))
                                                     for ids, _, _ in splits["train"][:3]))

    def testOfflineAndResume(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--tiny", "--out", tmp, "--rates", ".001", "--arms", "default", "ce",
                    "--protocol", "steps", "--steps", "3"]
            runScreen(args)
            summary = Path(tmp)/"summary.json"
            initial = json.loads(summary.read_text())
            self.assertEqual(len(initial["rows"]), 4)
            self.assertEqual(len({row["totalTokens"] for row in initial["rows"].values()}), 1)
            runScreen(args)
            self.assertEqual(initial, json.loads(summary.read_text()))
            with self.assertRaises(ValueError):
                runScreen(args+["--seed", "32"])
