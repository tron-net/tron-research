import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mindbench import discovery


class Discovery(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'new'
            old = Path(tmp)/'unused'
            discovery.run(out, old, True)
            self.assertFalse(old.exists())
            status = json.loads((out/'status.json').read_text())
            self.assertTrue(status['complete'])
            report = (out/'CAPABILITIES.md').read_text()
            for phrase in ('fixture only', '## THEORY', 'hybrid', 'Where recall fails',
                           'corrected binding', 'quiet sensor', 'Hebbian', 'paired SE'):
                self.assertIn(phrase, report)
            # Exercise the extra sections only included in the GPU report.
            ctx = discovery.Session(out, old, False)
            discovery.report(ctx, True)
            full = (out/'CAPABILITIES.md').read_text()
            for phrase in ('limited data', 'What Tron is good at', 'What Tron is not good at'):
                self.assertIn(phrase, full)
            with self.assertRaises(FileExistsError):
                discovery.run(out, old, True)

    def test_failed_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'new'
            with patch.object(discovery.efficiency12, 'run', side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    discovery.run(out, None, True)
            self.assertFalse(json.loads((out/'status.json').read_text())['complete'])
            self.assertIn('INCOMPLETE', (out/'CAPABILITIES.md').read_text())
