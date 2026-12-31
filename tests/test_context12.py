import unittest
from unittest.mock import Mock

import torch
from torch.nn import functional as F

from mind.filters import Codec
from mind.model import Config, Transformer, TronChat
from mindbench.context12 import bits, byte_counts, run


class ContextTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        cfg = Config(width=32, layers=2, context=16)
        self.pair = TronChat(cfg).eval(), Transformer(cfg).eval(), Codec()

    @torch.inference_mode()
    def test_exact_sliding(self):
        seq = list(range(65))
        for model in self.pair[:2]:
            for cut in (1, 16, 22, 63):
                actual = bits(model, seq[:cut], seq[cut:], batch=5)
                gold = []
                for i in range(cut, len(seq)):
                    prefix = torch.tensor(seq[:i])[:, None]
                    logits, _ = model(prefix)
                    gold.append(-F.log_softmax(logits[-1, 0], 0)[seq[i]] / torch.log(torch.tensor(2.)))
                torch.testing.assert_close(actual.float(), torch.stack(gold))

    def test_suite(self):
        ctx = Mock(toy=True)
        ctx.pair.return_value = self.pair
        run(ctx)
        self.assertEqual(ctx.emit.call_count, 2)
        _, rows, details = ctx.emit.call_args.args
        self.assertTrue(rows)
        for stream in details['streams'].values():
            for side in ('tron', 'transformer'):
                scores = stream[side]
                self.assertEqual(scores['first']['tokens'], sum(
                    r['tokens'] for k, r in scores.items() if k.startswith('positions')))
                self.assertAlmostEqual(scores['repeat gain']['bpb'],
                                       scores['first']['bpb']-scores['second']['bpb'])
            for key in ('remote gain', 'repeat gain after window'):
                self.assertAlmostEqual(stream['transformer'][key]['bpb'], 0., places=5)

    def test_byte_counts(self):
        codec = Mock()
        codec.bpe.id_to_token.side_effect = ['Ã', '©', 'Ġfox']
        self.assertEqual(byte_counts(codec, [1, 2, 3]).tolist(), [1, 1, 4])
