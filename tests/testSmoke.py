import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from slate.data import ByteRent, documents, tiles
from slate.probes import example, promptTiles
from slate.train import train


class SmokeTests(unittest.TestCase):
    def testPackedRunAndBenchmark(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            command = [sys.executable, "-m", "slate.smoke", "--tiny", "--packed", "--tile", "128",
                       "--steps", "2", "--trials", "1", "--distances", "12", "--out", root,
                       "--benchmark", "--benchSteps", "1", "--sweeps", "1"]
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL, timeout=60)
            rows = json.loads((path/"summary.json").read_text())
            self.assertEqual(len({row["metrics"]["totalTokens"] for row in rows.values()}), 1)
            self.assertTrue(all(row["metrics"]["totalBytes"] > 0 for row in rows.values()))
            saved = torch.load(path/"slate.pt", weights_only=True)
            self.assertIsNone(saved["state"])
            self.assertEqual(saved["signature"]["config"]["sweeps"], 1)
            self.assertIn("alignment", saved["metrics"])
            bench = [json.loads(line) for line in (path/"benchmark.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["tokensPerSecond"] > 0 for row in bench))
            self.assertTrue({"slate", "reference", "transformer", "mamba"} <= {r["case"] for r in bench})

    def testProbeDistancesAndFormats(self):
        for task in ("needle", "copy", "associative"):
            source, query, answer = example(task, 17)
            for distance in (16, 1024):
                chunks = list(promptTiles(source, query, distance, 17, 32, "cpu"))
                prompt = torch.cat(chunks).tolist()
                self.assertEqual(len(prompt), 1+len(source)+distance+len(query))
                self.assertEqual(prompt[-len(query):], query)
                self.assertEqual(source[-len(answer):], answer)
                if task == "associative":
                    self.assertNotEqual(source[-5:-1], query[-4:])
                    self.assertTrue(all(65 <= c <= 90 for c in prompt[2+len(source):4+len(source)]))
                else:
                    self.assertEqual(source[-len(answer)-4:-len(answer)], query[-4:])

    def testCrashAtPartialAccumulation(self):
        torch.set_num_threads(1)
        codec = ByteRent.fit([b"example stream, hello world."*8], 320)

        def brokenStream():
            stream = tiles(documents("synthetic"), codec, 16)
            for _ in range(3):
                yield next(stream)
            raise RuntimeError("injected data failure")

        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            codec.save(path/"tokenizer.json")
            with self.assertRaisesRegex(RuntimeError, "injected"):
                train("slate", path, codec, brokenStream(), "tiny", 3, 2, 10, "cpu", {})
            saved = torch.load(path/"slate.pt", weights_only=True)
            self.assertEqual((saved["reason"], saved["step"], saved["cursor"]), ("crash", 1, 2))
            self.assertEqual(saved["state"]["position"], 32)

    def testSigtermResumeAndProbes(self):
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)/"run"
            clean = Path(root)/"clean"
            command = [sys.executable, "-m", "slate.smoke", "--tiny", "--steps", "9",
                       "--saveEvery", "7", "--out"]
            with subprocess.Popen(command+[str(run)], stdout=subprocess.PIPE, text=True) as process:
                for line in process.stdout:
                    if '"step": 1,' in line:
                        os.kill(process.pid, signal.SIGTERM)
                        break
                process.communicate(timeout=30)
                self.assertEqual(process.returncode, 143)
            checkpoint = torch.load(run/"slate.pt", weights_only=True)
            self.assertEqual(checkpoint["reason"], "SIGTERM")
            self.assertLess(checkpoint["step"], 9)
            for folder in (run, clean):
                subprocess.run(command+[str(folder)], check=True, stdout=subprocess.DEVNULL, timeout=60)
            resumed, reference = [torch.load(folder/"slate.pt", weights_only=True)
                                  for folder in (run, clean)]
            for key in ("model", "state", "rng", "scheduler", "optimizer", "replay", "cursor"):
                torch.testing.assert_close(resumed[key], reference[key], rtol=0, atol=0)
            summary = json.loads((run/"summary.json").read_text())
            self.assertEqual(set(summary), {"slate", "transformer", "mamba"})
            self.assertEqual(len({row["metrics"]["totalBytes"] for row in summary.values()}), 1)
            for row in summary.values():
                self.assertGreater(row["metrics"]["bpb"], 0)
                self.assertGreater(row["metrics"]["totalTokens"], row["metrics"]["tokens"])
                self.assertGreater(row["metrics"]["trainBpb"], 0)
                self.assertEqual({cell["task"] for cell in row["probes"]},
                                 {"needle", "copy", "associative"})
                self.assertGreater(len({cell["distance"] for cell in row["probes"]}), 1)
