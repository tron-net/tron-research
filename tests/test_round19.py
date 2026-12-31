import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from bench3 import budget19
from bench3.events19 import Event, generate, reference
from bench3.learn19 import Controller, TEXTS, batch, encode, sizes
from bench3.plain19 import Plain, endpoints, predict
from bench3.proof19 import estimates, evaluate, failures
from bench3.report19 import report
from bench3.round19 import previous, traces, train
from bench3.state19 import Eager, EXACT, Graph, NONE, Pointer, replay

torch.set_num_threads(1)


class TestState(unittest.TestCase):
    def test_twins_redirect_detach_reload(self):
        for cls in (Graph, Pointer, Eager):
            g = cls({2: 1, 3: 1, 4: 1})
            for i in range(2):
                g.update(Event(i, i+5), None)
            g.update(Event(2, 0, 0, 1), 0)
            g.update(Event(3, 0, 2, 1), 0)
            g.update(Event(4, 2, 2, 1), 2)
            before = g.dump()
            self.assertEqual([g.query(i, []) for i in (3,4)], [7,7])
            self.assertEqual(before, g.dump())
            g.update(Event(2, 1, 0, 1), 1)
            if cls is Graph:
                self.assertEqual(len(before), 192)
                self.assertEqual([i for i,v in enumerate(g.dump()) if v != before[i]], [130])
                self.assertEqual((g.add, g.remove, g.writes, g.changed), (3,1,6,6))
            self.assertEqual([g.query(i, []) for i in (3,4)], [0,7])
            g.update(Event(3, 2, 2, 1), 2)
            self.assertEqual(g.row(3), (1,7,NONE))
            g.update(Event(1, 1), None)
            saved = g.dump()
            g.reset({})
            self.assertEqual(g.row(3), (NONE,)*3)
            g.load(saved)
            self.assertEqual([g.query(i, []) for i in (3,4)], [0,7])
            g.update(Event(3, 0, 2, 1), 0)
            self.assertEqual(g.row(3), (1,NONE,2))

    def test_isolation(self):
        a, b = Graph({}), Graph({})
        a.update(Event(0, 3), None)
        b.update(Event(0, 4), None)
        a.reset({})
        self.assertEqual(a.dump(), bytes([255])*192)
        self.assertEqual(b.query(0, []), 4)
        with self.assertRaises(ValueError):
            a.load(bytes(193))

    def test_structure_and_paths(self):
        for f in (1,4,16):
            ep = generate(np.random.default_rng(2019), f)
            self.assertEqual(len(ep.detached), (f+1)//2)
            self.assertEqual(len(ep.phases[2]), 129)
            self.assertEqual(len({e.node for e in ep.phases[2][1:]}), 6)
            commands = {e:e.value for group in ep.phases for e in group if e.a >= 0}
            self.assertTrue(all(e.a != e.b for e in commands))
            gold = reference(ep)
            for mode in ("tron","pointer","eager","restore","snapshot","live"):
                ans, paths, cost = replay(ep, commands, EXACT, mode, ([],[]))
                if mode in ("restore","snapshot"):
                    self.assertEqual(ans[1], gold[0])
                elif mode == "live":
                    self.assertEqual(ans[1][f:], gold[1][:f])
                else:
                    self.assertEqual(ans, gold)
                if mode == "tron":
                    self.assertEqual(cost["diff"], 1)
                    self.assertEqual(list(map(len, paths[0])), [3]*f+[1]*f)
                if mode == "eager":
                    self.assertEqual(cost["redirect"], f+4)
                    self.assertEqual(cost["bytes"], 4352)


class TestLearning(unittest.TestCase):
    def test_bfloat16(self):
        data = batch(np.random.default_rng(19), encode(TEXTS), 32)
        for model in (Controller(), Controller(True), Plain()):
            extra = (endpoints(19, 0, 32, "cpu"),) if isinstance(model, Plain) else ()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss = model.loss(*data, *extra)
            self.assertEqual(loss.dtype, torch.float32)
            loss.backward()
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                if extra:
                    predict(model.eval(), [generate(np.random.default_rng(19),1)], "test")
                else:
                    model.freeze()

    def test_match_and_no_padding_leak(self):
        cfg = sizes()
        for key in cfg["tron"]:
            self.assertLess(abs(cfg["transformer"][key]/cfg["tron"][key]-1), .01)
        self.assertLess(abs(sum(p.numel() for p in Plain().parameters())/6916-1), .01)
        for model in (Controller(), Controller(True)):
            x = encode([TEXTS[0]])
            padded = model(x)
            with torch.no_grad():
                model.emb.weight[0].fill_(42.)
            torch.testing.assert_close(padded, model(x))
            for p in model.parameters():
                p.data.zero_()
            actions, table = model.freeze()
            self.assertEqual(set(actions.values()), {0})
            self.assertEqual(table, [[0]*8]*2)

    def test_causal(self):
        m = Plain().eval()
        records = torch.randint(1, 100, (3,12,5))
        old = m(records, [8,11])
        records[:,9:] = 1
        torch.testing.assert_close(old[:,0], m(records, [8,11])[:,0])
        together = m(records, [10,11], True)
        single = m(records[:,list(range(10))+[11]], [10], True)
        torch.testing.assert_close(together[:,1], single[:,0])

    def test_resume(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/"a", Path(d)/"b"
            a.mkdir()
            b.mkdir()
            train(a, dict(device="cpu", steps=2), 19, io.StringIO())
            for folder in (a,b):
                train(folder, dict(device="cpu", steps=3), 19, io.StringIO())
            def weights(folder):
                return torch.load(folder/"checkpoint.pt", weights_only=True)["models"]
            torch.testing.assert_close(weights(a), weights(b), rtol=0, atol=0)


class TestGates(unittest.TestCase):
    def test_controls(self):
        episodes = [generate(np.random.default_rng(i),4) for i in range(4)]
        exact = ({t:i%4 for i,t in enumerate(TEXTS)}, EXACT)
        wrong = ({t:0 for t in TEXTS}, EXACT)
        frozen = [wrong,exact,Plain().eval()]
        bad = evaluate(episodes, frozen, "test", 19, draws=10)
        self.assertIn("restore_drop", bad["failures"])
        good = evaluate(episodes, frozen, "test", 19, gold_actions=True, draws=10)
        self.assertFalse(good["failures"])
        self.assertEqual(good["mean"]["gain_noise"], 4)
        self.assertEqual(good["mean"]["reverted"], 1)

    def test_thresholds(self):
        boundary = dict(joint=.95, preserved=.98, detached=.9, stale=.05, one_row=1,
                        restore_drop=.5, snapshot_drop=.5, live_drop=.5)
        self.assertFalse(failures(boundary))
        for key in boundary:
            self.assertEqual(failures({**boundary,key: .051 if key == "stale" else 0}), [key])
        _, ci = estimates([dict(a=i,b=-i) for i in range(12)], 19)
        np.testing.assert_allclose(ci["a"], -np.array(ci["b"])[::-1])
        with tempfile.TemporaryDirectory() as d:
            v = report(d, dict(smoke=False, sizes={}, seeds=[]), [], True)
            self.assertTrue(v.startswith("BLOCKED"))

    def test_missing_trace(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder/"main").mkdir()
            for name in ("events", "queries", "episodes"):
                (folder/"main"/(name+".jsonl")).write_text("{}\n")
            summary = folder/"summary.json"
            means = dict(joint=1, preserved=1, detached=1, stale=0, one_row=1,
                         restore_drop=1, snapshot_drop=1, live_drop=1)
            summary.write_text(json.dumps(dict(seed=19, f=4, n=1, failures=[], mean=means,
                                               diagnostics={}, trace_bytes=traces(folder, False))))
            self.assertIsNotNone(previous(summary, 19, 4, 1))
            (folder/"main/queries.jsonl").unlink()
            self.assertIsNone(previous(summary, 19, 4, 1))

    def test_budget(self):
        self.assertEqual(budget19.allowance(0,0,2.5), 6590)
        self.assertEqual(budget19.allowance(0,4,5), 710)
        self.assertLessEqual(budget19.allowance(6600,1,2), 0)
        with tempfile.TemporaryDirectory() as d, patch.object(budget19,"OUT",Path(d)), \
             patch("sys.argv", ["test","--resume"]), patch.dict("os.environ", {}, clear=True), \
             patch("subprocess.call", return_value=124) as call:
            (Path(d)/"budget.json").write_text(json.dumps(dict(seconds=6000,usd=1)))
            with self.assertRaises(SystemExit) as exit:
                budget19.main()
            self.assertEqual(exit.exception.code,124)
            self.assertIn("590s",call.call_args.args[0])
            self.assertGreater(json.loads((Path(d)/"budget.json").read_text())["seconds"],6000)
