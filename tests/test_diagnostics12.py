import json
from pathlib import Path
import tempfile
import unittest

import torch

from mindbench import efficiency12, recall12
from mindbench.session12 import Session


class Diagnostics(unittest.TestCase):
    def test_storage_views(self):
        x = torch.arange(512)
        self.assertEqual(efficiency12.backing_bytes([x[0:1], x[-2:]]), 512*8)

    def test_frozen(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            ctx = Session(Path(tmp), None, True)
            recall12.run(ctx)
            data = json.loads((ctx.out/'recall.json').read_text())['details']
            for row in data['40']['transformer']:
                self.assertEqual(row['name_advantage_nats'], 0)
            self.assertIn('column_swap_cost_nats', data['0']['tron'][0])
            efficiency12.run(ctx)
            timing = json.loads((ctx.out/'efficiency.json').read_text())['details']['cpu']
            for arm in range(2):
                self.assertEqual(timing['32'][arm]['state_bytes'], timing['128'][arm]['state_bytes'])
                self.assertGreater(timing['32'][arm]['median_ms'], 0)
            self.assertIn('initial_letter', data['0']['tron'][0])
            for case in data['0']['tron']:
                self.assertIn(case['familiar_exact'], (0, 1))
                self.assertIn(case['paraphrase_exact'], (0, 1))
                self.assertEqual(case['first_error'] is None, bool(case['exact']))
                self.assertEqual(case['exact'], case['spelling']*case['terminator'])
