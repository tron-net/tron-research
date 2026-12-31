import contextlib
import csv
import json
import math
import io
import itertools
import importlib.util
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from mind.chat import load, generate
from mind.filters import Codec, encode, decode
from mind.model import Config, TronChat, Transformer
from mindbench.run import Learner, flops_per_token, run, toy_sources
from mindbench.streams import chat_batches, split_chat


class MindTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.cfg = Config(width=32, layers=2, context=128)

    @torch.inference_mode()
    def testPrefixAndCarry(self):
        ids = torch.randint(257, (107, 2))
        for cls in (TronChat, Transformer):
            model = cls(self.cfg).eval()
            frozen = {k: v.clone() for k, v in model.state_dict().items()}
            whole, _ = model(ids)
            before, state = model(ids[:53])
            after, _ = model(ids[53:], state)
            isolated, _ = model(ids[:, :1])
            torch.testing.assert_close(whole, torch.cat([before, after]), atol=2e-5, rtol=1e-5)
            torch.testing.assert_close(whole[:, :1], isolated, atol=2e-5, rtol=1e-5)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, frozen[k]))

    def testPlasticity(self):
        model = TronChat(self.cfg)
        scores, (_, (_, bank)) = model(torch.randint(257, (64, 2)))
        scores[-8:].square().mean().backward()
        for module in (model.columns.write, model.columns.address, model.columns.query,
                       model.columns.read, model.halt, model.planes[0].drive):
            self.assertGreater(module.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.logic.root.grad.abs().sum().item(), 0)
        with torch.no_grad():
            self.assertGreater(bank.abs().sum().item(), 0)
            model.columns.threshold.fill_(100)
            rate = torch.zeros(*bank.shape[:-1])
            x = torch.randn(1025, 2, 32)
            y, (_, after) = model.columns(x, (rate, bank))
            self.assertTrue(torch.equal(after, bank))
            empty, _ = model.columns(x, None)
            self.assertFalse(torch.equal(y[-1], empty[-1]))

    def testReplyMask(self):
        codec = Codec()
        dialog = [{'role': 'user', 'content': 'π?'},
                  {'role': 'assistant', 'content': '3.14'}]
        x, y = next(chat_batches(codec, itertools.repeat(dialog), [0]*2048, 128, 2, 11))
        n = len(codec.prompt('π?'))
        self.assertEqual(x[:n, 0].tolist(), codec.prompt('π?'))
        self.assertTrue((y[:n-1, 0] == -100).all())
        answer = codec.reply('3.14')
        self.assertEqual(y[n-1:n-1+len(answer), 0].tolist(), answer)
        self.assertEqual(encode(decode(range(256))), list(range(256)))

    def testProductionBudget(self):
        for vocab in (257, 8193):
            cfg = Config(vocab=vocab, inner=2816)
            with torch.device('meta'):
                a, b = TronChat(cfg), Transformer(cfg)
            ratio = sum(p.numel() for p in b.parameters())/sum(p.numel() for p in a.parameters())
            self.assertLess(abs(ratio-1), .1)
            self.assertGreaterEqual(flops_per_token(b), flops_per_token(a))

    def testChatHoldout(self):
        def dialogue(reply):
            return [dict(role='user', content='A?'), dict(role='assistant', content=reply)]
        one, two = dialogue('π'), dialogue('other')
        held, train = split_chat(Codec(), iter([one, one, two]), 128, 1)
        self.assertEqual(list(train), [two])
        self.assertEqual(held, [(Codec().prompt('A?'), encode(' π'), 3)])

    def testMissingBpeFailsBeforeReading(self):
        from mindbench.streams import prepare
        with patch.dict('sys.modules', tokenizers=None):
            with self.assertRaises(ImportError):
                prepare(None, False)
            with self.assertRaises(ImportError):
                Codec.fit([b'abc'])

    @unittest.skipUnless(importlib.util.find_spec('tokenizers'), 'requires tokenizers')
    def testBpeRecipe(self):
        self.checkRecipe(True)

    def testRecipe(self):
        self.checkRecipe(False)

    def checkRecipe(self, bpe):
        sample = ' the river bends here. π café 🌊'
        web = ((str(i)+sample*12).encode() for i in itertools.count())
        chat = ([dict(role='user', content=str(i)), dict(role='assistant', content='3.14')]
                for i in itertools.count())
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            updates = []
            original = Learner.update

            def observe(learner, *args, **kwargs):
                if learner.name == 'transformer' and updates.count('transformer') == 1:
                    self.assertTrue((root/'chat.pt').exists())
                    self.assertTrue((root/'tron_samples.txt').exists())
                    self.assertTrue((root/'tron_metrics.json').exists())
                    for name in ('transformer.pt', 'side_by_side.txt', 'metrics.json'):
                        self.assertFalse((root/name).exists())
                updates.append(learner.name)
                original(learner, *args, **kwargs)

            with patch.object(Learner, 'update', observe):
                result = run(root, web, chat, toy=True, toy_bpe=bpe)
            self.assertEqual(updates[:5], ['tronChat', 'transformer'] + ['tronChat']*3)
            self.assertEqual(set(updates[5:]), {'transformer'})
            self.assertEqual(result['complete'], True)
            self.assertTrue(result['budget_matched'])
            saved = json.loads((root/'metrics.json').read_text())
            a, b = saved['tronChat'], saved['transformer']
            for stage in ('web', 'chat'):
                for key in ('training_flops', 'wall_seconds', 'tokens'):
                    self.assertGreaterEqual(b[stage][key], a[stage][key])
            self.assertLess(abs(b['parameters']/a['parameters']-1), .1)
            for stats in (a, b):
                self.assertEqual(stats['training_flops'], stats['tokens']*stats['flops_per_token'])
                self.assertEqual(stats['held_chat']['bytes'], 5)
                self.assertAlmostEqual(stats['held_chat']['loss']*stats['held_chat']['tokens']/5/math.log(2),
                                       stats['held_chat']['bpb'])
                self.assertGreater(stats['held_web']['bpb'], 0)
                self.assertEqual(len(stats['exact_by_gap']), 4)
            partial = json.loads((root/'tron_metrics.json').read_text())
            self.assertNotIn('transformer', partial)
            self.assertEqual(partial['tronChat'], a)
            self.assertTrue(partial['tron_complete'])
            samples = (root/'tron_samples.txt').read_bytes().decode()
            self.assertEqual(samples.count('--- '), 20)
            with (root/'side_by_side.txt').open(newline='') as f:
                rows = list(csv.DictReader(f, delimiter='\t'))
            self.assertEqual(len({r['dialog'] for r in rows}), 20)
            rebuilt = ''.join((f"--- {r['dialog']} ---\n" if r['turn'] == '1' else '')
                              + 'User: '+r['User']+'\nTron:'+r['tronChat']+'\n' for r in rows)
            self.assertEqual(rebuilt, samples)
            self.assertTrue(all(r['transformer'] is not None and r['tronChat'] is not None
                                for r in rows))
            for name, cls in [('chat.pt', TronChat), ('transformer.pt', Transformer)]:
                model, codec = load(root/name, 'cpu')
                self.assertIsInstance(model, cls)
                self.assertEqual(codec.end+1, model.cfg.vocab)
                self.assertEqual(codec.bpe is not None, bpe)
                if bpe:
                    self.assertGreater(codec.end, 256)
                    self.assertLess(len(codec.encode(sample)), len(sample.encode()))
                    self.assertEqual(codec.decode(codec.encode(sample)), sample)
                    self.assertEqual(codec.reply(sample)[-1], codec.end)
                    self.assertEqual(codec.encode(sample), Codec(codec.spec).encode(sample))
                response, state = generate(model, codec, codec.prompt('π?'), limit=2)
                self.assertIsInstance(response, str)
                self.assertIsNotNone(state)

    def testEqualFlopsControlOnly(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            run(root, *toy_sources(), toy=True)
            def originals():
                return {p.name: (p.stat().st_mtime_ns, p.read_bytes())
                        for p in root.iterdir() if 'eqflops' not in p.name}

            before = originals()
            partial = json.loads((root/'tron_metrics.json').read_text())
            with patch('mindbench.run.TronChat', side_effect=AssertionError), \
                    patch.object(Codec, 'fit', side_effect=AssertionError):
                run(root, *toy_sources(), toy=True, control_only=True, match='flops')
            self.assertEqual(before, originals())
            result = json.loads((root/'metrics_eqflops.json').read_text())
            self.assertEqual(result['tronChat'], partial['tronChat'])
            self.assertTrue(result['budget_matched'] and result['complete'])
            for stage in ('web', 'chat'):
                target, actual = (result[name][stage] for name in ('tronChat', 'transformer'))
                for key in ('steps', 'tokens', 'targets'):
                    self.assertEqual(target[key], actual[key])
                self.assertEqual(actual['replay_steps'], 0)
                self.assertGreaterEqual(actual['training_flops'], target['training_flops'])
                self.assertGreater(actual['wall_seconds'], 0)
            for name in ('transformer-web-eqflops.pt', 'transformer-eqflops.pt'):
                self.assertIsInstance(load(root/name, 'cpu')[0], Transformer)
            def prompts(name):
                with (root/name).open(newline='') as f:
                    return [row[:4] for row in csv.reader(f, delimiter='\t')]
            self.assertEqual(prompts('side_by_side.txt'), prompts('side_by_side_eqflops.txt'))

    def testEqualFlopsPrefixMismatch(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            run(root, *toy_sources(), toy=True)
            web, chat = toy_sources()
            changed = (doc.replace(b'river', b'creek') for doc in web)
            with self.assertRaisesRegex(ValueError, 'tape prefix'):
                run(root, changed, chat, toy=True, control_only=True, match='flops')
            self.assertFalse((root/'transformer-web-eqflops.pt').exists())

    def testLegacyControlMatchesFreshSinglePass(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            fresh = run(root, *toy_sources(), toy=True, match='flops')
            legacy = root/'legacy'
            legacy.mkdir()
            for name in ('chat.pt', 'tron_samples.txt'):
                (legacy/name).write_bytes((root/name).read_bytes())
            partial = json.loads((root/'tron_metrics.json').read_text())
            for stage in ('web', 'chat'):
                for key in ('prefix_batches', 'prefix_sha256', 'tape_sha256'):
                    del partial['tronChat'][stage][key]
            (legacy/'tron_metrics.json').write_text(json.dumps(partial))
            rebuilt = run(legacy, *toy_sources(), toy=True, match='flops', control_only=True)
            for stage in ('web', 'chat'):
                self.assertEqual(fresh['transformer'][stage]['last_loss'],
                                 rebuilt['transformer'][stage]['last_loss'])
            self.assertEqual((root/'side_by_side_eqflops.txt').read_bytes(),
                             (legacy/'side_by_side_eqflops.txt').read_bytes())
