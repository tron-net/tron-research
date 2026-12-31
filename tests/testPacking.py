import unittest
from dataclasses import replace

import torch

from slate import data
from slate.controls import Control
from slate.model import Slate, sizes


class PackingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def testNoTruncation(self):
        codec = data.ByteRent.fit([], 272)
        records = [b"ab", b"123456", b"cde", b"fg"]
        batches = list(data.packs(records, codec, 5))
        self.assertEqual(batches, [(list(b"abcde"), [2, 3], 5), (list(b"fg"), [2], 2)])

    def testPackedIsolation(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def testPackedCuda(self):
        self.compare("cuda")

    def compare(self, device):
        cfg = replace(sizes["tiny"], slots=4, codes=2)
        records = [b"abcdabcdab", b"ab", b"abcdabcdabc", b"A", b"abcde"*8]
        batch, = data.packs(records, data.ByteRent.fit([], 272), 80)
        ids, targets, layout = data.unpack(batch, cfg.stride, device)
        self.assertEqual(targets.tolist(), list(b"".join(records)))
        for name in ("slate", "transformer", "mamba"):
            model = (Slate(cfg) if name == "slate" else Control(name, cfg)).to(device)
            outputs = []
            for part in ids.split(batch[1]):
                self.assertEqual(part[0], 256)
                outputs.append(model(part)[0])
            expected = torch.cat(outputs)
            actual, state, aux, stats = model(ids, targets=targets, layout=layout)
            self.assertIsNone(state)
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
            sparse, _, cost, info = model(ids, targets=targets, layout=layout, targetOnly=True)
            torch.testing.assert_close(cost, aux)
            if name == "slate":
                torch.testing.assert_close(info["brier"], stats["brier"])
            selected = expected.gather(1, targets[:, None]).flatten()
            torch.testing.assert_close(sparse, selected, atol=3e-5, rtol=3e-5)
            grads = []
            for scores in (selected, sparse):
                model.zero_grad(set_to_none=True)
                scores.mean().backward()
                grads.append([p.grad for p in model.parameters()])
            torch.testing.assert_close(*grads, atol=5e-5, rtol=5e-5)

    def testShortRecords(self):
        cfg = sizes["tiny"]
        batch = ([1, 2, 3], [1, 1, 1], 3)
        ids, targets, layout = data.unpack(batch, cfg.stride, "cpu")
        out, _, aux, stats = Slate(cfg)(ids, targets=targets, layout=layout)
        self.assertTrue(torch.isfinite(aux))
        self.assertEqual(stats["futureLoss"] + stats["alignment"], 0)
        torch.testing.assert_close(out[0], out[-1])
