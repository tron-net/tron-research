import unittest

import torch

from slate.recall import probeRecall


class RecallTests(unittest.TestCase):
    def testOverwriteResetAndEviction(self):
        torch.set_num_threads(1)
        expected = probeRecall(1024, 16, tile=113)
        self.assertEqual(expected, probeRecall(1024, 16, tile=64))
        self.assertEqual((expected["original"], expected["latest"]), (8, 8))
        for key in ("wrong", "editedHits", "resetHits"):
            self.assertEqual(expected[key], 0)
        expired = probeRecall(1024, 16, ring=128, tile=113)
        self.assertEqual(expired["exact"], 0)
