import tempfile
import unittest
from pathlib import Path

import torch

from slate.controls import Control
from slate.data import ByteRent, documents, tiles
from slate.ledger import ledger
from slate.model import sizes


class InputTests(unittest.TestCase):
    def testRoundTrip(self):
        corpus = b"abc def def ghi\n" * 40
        codec = ByteRent.fit([corpus], 320)
        self.assertLess(len(codec.encode(corpus)), len(corpus))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"tokens.json"
            codec.save(path)
            restored = ByteRent.load(path)
            for raw in (b"", bytes(range(256))*3, b" \xff\x00<RESET>", "नमस्ते".encode(), corpus):
                ids = restored.encode(raw)
                self.assertEqual(ids, codec.encode(raw))
                self.assertEqual(raw, restored.decode(ids))
                self.assertFalse(set(ids).intersection(range(256, 272)))

    def testDocumentTiles(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"local.txt"
            path.write_bytes(b"abcdefg\nxyz")
            stream = tiles(documents(str(path)), ByteRent.fit([], 272), 5)
            self.assertEqual(next(stream), ([256, 97, 98, 99, 100, 101], True, 5))
            self.assertEqual(next(stream), ([101, 102, 103, 10], False, 3))
            self.assertEqual(next(stream), ([256, 120, 121, 122], True, 3))
            self.assertTrue(next(stream)[1])

    def testMatchedControls(self):
        torch.set_num_threads(1)
        for name in ("transformer", "mamba"):
            for size in ("proxy", "tiny"):
                cfg = sizes[size]
                with torch.device("meta"):
                    control = Control(name, cfg)
                count = sum(p.numel() for p in control.parameters())
                self.assertLess(abs(count/ledger(cfg)["params"] - 1), .02, (name, count))
            control = Control(name, cfg)
            ids = torch.randint(320, (83,))
            full = control(ids)[0]
            state = None
            parts = []
            for tile in ids.split(9):
                scores, state, *_ = control(tile, state)
                parts.append(scores)
            torch.testing.assert_close(full, torch.cat(parts), atol=1e-5, rtol=1e-5)
            full.mean().backward()
            for param in control.parameters():
                self.assertTrue(torch.isfinite(param.grad).all())
