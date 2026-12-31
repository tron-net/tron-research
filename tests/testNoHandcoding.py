"""Regression tripwires. Source review is still needed for semantic shortcuts."""
import ast
import itertools
from pathlib import Path
import tempfile
import time
import unittest

import torch

from mind.filters import Codec
from mind.model import Config, Transformer, TronChat
from mindbench.run import Learner, train_control, train_stage
from mindbench.streams import web_batches, chat_batches


def audit(source):
    for node in ast.walk(ast.parse(source)):
        def reject():
            raise AssertionError(f'possible semantic shortcut at line {node.lineno}')
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [node.module] if isinstance(node, ast.ImportFrom) else [
                item.name for item in node.names]
            if any(m and m.split('.')[0] in ('re', 'regex', 'mindbench') for m in modules):
                reject()
        if isinstance(node, ast.Match):
            reject()
        if isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
            if any(isinstance(c, ast.Constant) and isinstance(c.value, str)
                   for c in ast.iter_child_nodes(node)):
                reject()
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in (
                    'split', 'partition', 'startswith', 'endswith', 'find', 'match', 'search'):
                if isinstance(node.func.value, ast.Constant) or any(
                        isinstance(a, ast.Constant) and isinstance(a.value, str) for a in node.args):
                    reject()
            if isinstance(node.func, ast.Name) and node.func.id == 'dict' and node.keywords:
                reject()
        if isinstance(node, ast.Compare):
            for c in ast.iter_child_nodes(node):
                if isinstance(c, ast.Constant) and isinstance(c.value, str) and c.value not in ('cpu', '__main__'):
                    reject()
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            if isinstance(node.value.value, str) and len(node.value.value.split()) > 1:
                reject()


class NoHandcoding(unittest.TestCase):
    def testMind(self):
        for path in (Path(__file__).resolve().parents[1]/'mind').rglob('*.py'):
            with self.subTest(path=path):
                audit(path.read_text())

    def testRejectsShortcuts(self):
        for source in ("places=['Paris','London']", "names='Jim Joe'.split()",
                       "import re as pattern", "from regex import search",
                       "match word:\n case 'Hi': pass", "replies={'Hello':'Hi'}",
                       "if 'town' in prompt: pass", "if text.startswith('Hi'): pass"):
            with self.assertRaises(AssertionError):
                audit(source)

    def testIdenticalStreams(self):
        torch.set_num_threads(1)
        codec = Codec()
        cfg = Config(width=32, layers=2, context=128)
        web = web_batches(codec, itertools.repeat(b'abc '*128), 128, 2)
        chats = chat_batches(codec, itertools.repeat([
            dict(role='user', content='Input'), dict(role='assistant', content='Reply')]),
            list(range(256)), 128, 2, 7)
        with tempfile.TemporaryFile() as tape:
            batches = itertools.chain(itertools.islice(web, 2), itertools.islice(chats, 2))
            records = [[], []]
            learners = [Learner(cls(cfg), cls.__name__) for cls in (TronChat, Transformer)]
            for learner, seen in zip(learners, records):
                original = learner.update
                def record(pair, *args, seen=seen, original=original, **kwargs):
                    seen.append(torch.stack(pair))
                    original(pair, *args, **kwargs)
                learner.update = record
            train_stage(learners, 'web', batches, tape, time.monotonic()+60, lambda: None,
                        max_pairs=4, smoke_steps=2)
            self.assertEqual(len(records[1]), 2)
            train_control(learners[1], 'web', learners[0].stats, tape, (128, 2),
                          time.monotonic()+60, lambda: None)
            self.assertEqual(len(records[0]), 4)
            self.assertGreaterEqual(len(records[1]), 4)
            for i, pair in enumerate(records[1]):
                self.assertTrue(torch.equal(pair, records[0][i % 4]))
