import gzip
import json
import struct
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import torch
from tron_mnist.data import load_idx, load_mnist
from tron_mnist.model import EpisodicField, field
from tron_mnist.columns import PlasticColumns
from tron_mnist.trainer import new_model
from tron_mnist.preprocessing import deskew_center
from tron_mnist.trainer import choose_config, run_train, split_indices
from tron_mnist.report import write_report


def idx(path, value):
    shape = tuple(value.shape)
    raw = struct.pack('>I', 0x800 + len(shape)) + struct.pack('>' + 'I'*len(shape), *shape) + bytes(value.flatten().tolist())
    path.write_bytes(raw)


def synthetic(n):
    y = torch.arange(n) % 10
    x = torch.zeros(n, 28, 28, dtype=torch.uint8)
    for i in range(n):
        label = int(y[i])
        x[i, 3 + label * 2:5 + label * 2, 5:23] = 255
        x[i, 5:23, 3 + label * 2:5 + label * 2] = 150
    return x, y


class DataTests(unittest.TestCase):
    def test_idx_and_gzip_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            x, y = synthetic(12)
            for prefix in ('train', 't10k'):
                idx(root / (prefix+'-images-idx3-ubyte'), x)
                idx(root / (prefix+'-labels-idx1-ubyte'), y.byte())
            p = root / 'train-images-idx3-ubyte'
            (root / (p.name+'.gz')).write_bytes(gzip.compress(p.read_bytes()))
            p.unlink()
            self.assertTrue(torch.equal(load_mnist(root)[0], x))
            corrupt = root / 'bad'
            corrupt.write_bytes(struct.pack('>II', 0x801, 2) + b'\x01')
            with self.assertRaises(ValueError):
                load_idx(corrupt, 1)
            corrupt.write_bytes(struct.pack('>II', 0x802, 2) + b'\x01\x02')
            with self.assertRaises(ValueError):
                load_idx(corrupt, 1)

    def test_split_disjoint_and_reproducible(self):
        a, b = split_indices(100, 20)
        c, d = split_indices(100, 20)
        self.assertEqual(len(set(a.tolist()) & set(b.tolist())), 0)
        self.assertTrue(torch.equal(a, c) and torch.equal(b, d))


class MechanismTests(unittest.TestCase):
    def test_preprocessing_centers_and_blanks(self):
        images = torch.zeros(2, 28, 28, dtype=torch.uint8)
        images[0, 4:8, 8:12] = 255
        centered = deskew_center(images)
        coords = torch.arange(28).float()
        mass = centered[0].sum()
        self.assertAlmostEqual(float((centered[0].sum(0) * coords).sum() / mass), 13.5, places=3)
        self.assertAlmostEqual(float((centered[0].sum(1) * coords).sum() / mass), 13.5, places=3)
        self.assertEqual(float(centered[1].sum()), 0)
        self.assertTrue(torch.isfinite(centered).all())

    def test_local_field_and_episodic_writes(self):
        x, y = synthetic(20)
        x = x.float() / 255
        self.assertEqual(tuple(field(x, 14, .5).shape), (20, 588))
        model = EpisodicField(20, 14, 0.0, torch.device('cpu'))
        model.write(x[:10], y[:10])
        model.write(x[10:], y[10:])
        self.assertTrue(torch.equal(model.predict(x[:10], 1, 3, 4), y[:10]))
        with self.assertRaises(ValueError):
            model.write(x[:1], y[:1])

    def test_columns_fixed_state_and_mechanisms(self):
        x, y = synthetic(128)
        x = x.float() / 255
        config = {'model': 'tron', 'columns_per_class': 2, 'roots': 16,
                  'rate': .35, 'reward_rate': .08, 'rewire': True,
                  'reward': True, 'sleep': True, 'batch_size': 16}
        a = new_model(128, config, x.device, 7)
        b = new_model(60000, config, x.device, 7)
        self.assertEqual(a.state_numbers(), b.state_numbers())
        self.assertLessEqual(a.state_numbers(), 2_000_000)
        original_indices, original_weights = a.indices.clone(), a.weights.clone()
        a.write(x, y)
        self.assertFalse(torch.equal(a.weights, original_weights))
        self.assertFalse(torch.equal(a.indices, original_indices))
        self.assertGreater(float(a.lateral.abs().sum()), 0)
        self.assertGreater(float(a.eligibility.abs().sum()), 0)
        self.assertGreater(float(a.replay.abs().sum()), 0)
        self.assertEqual(a.state_numbers(), b.state_numbers())
        self.assertEqual(tuple(a.predict(x).shape), (128,))
        # Every redirected root moves to a local neighbour of an existing root.
        c = new_model(128, config, x.device, 7)
        for i in range(3):
            c.write(x[i*16:(i+1)*16], y[i*16:(i+1)*16])
        before = c.indices.clone()
        c.write(x[48:64], y[48:64])
        for row in range(c.columns):
            changed = c.indices[row][c.indices[row] != before[row]]
            for site in changed:
                self.assertIn(int(site), c.neighbors[before[row]].flatten().tolist())

    def test_reward_sign_and_prediction_do_not_mutate_state(self):
        x, _ = synthetic(16)
        x = x.float() / 255
        kwargs = dict(device=x.device, seed=2, columns_per_class=2, roots=16, batch_size=16)
        positive = PlasticColumns(**kwargs)
        negative = PlasticColumns(**kwargs)
        before = [t.clone() for t in positive.state_tensors()]
        labels = positive.predict(x)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, positive.state_tensors())))
        positive.write(x, labels)
        negative.write(x, (labels + 1) % 10)
        self.assertGreater(float(positive.eligibility.abs().sum()), 0)
        self.assertTrue(torch.allclose(positive.eligibility, -negative.eligibility))

    def test_ablations_change_learning_and_are_independent(self):
        x, y = synthetic(128)
        x = x.float() / 255
        kwargs = dict(device=x.device, seed=5, columns_per_class=2, roots=16, batch_size=16)
        full = PlasticColumns(**kwargs)
        off = {name: PlasticColumns(**kwargs, **{name: False}) for name in ('rewire', 'reward', 'sleep')}
        full.write(x, y)
        for model in off.values():
            model.write(x, y)
        self.assertFalse(torch.equal(full.indices, off['rewire'].indices))
        self.assertFalse(torch.equal(full.weights, off['reward'].weights))
        self.assertFalse(torch.equal(full.weights, off['sleep'].weights))
        self.assertEqual(float(off['sleep'].replay.abs().sum()), 0)

    def test_timer_excludes_evaluation_and_synchronizes(self):
        x, y = synthetic(128)
        x = x.float() / 255
        config = {'resolution': 14, 'edge_weight': 0.0, 'k': 1}
        with mock.patch('tron_mnist.trainer.time.perf_counter', side_effect=[1., 1.02, 2., 2.01, 10., 10.03, 11., 11.02]), \
             mock.patch('tron_mnist.trainer.sync') as barrier, \
             mock.patch.object(EpisodicField, 'predict', return_value=y[:5]):
            points, _, _ = run_train(x, y, x[:5], y[:5], 0, config, 'frontier')
        self.assertAlmostEqual(points[-1]['train_seconds'], .05)
        self.assertAlmostEqual(points[-1]['inference_seconds'], .02)
        self.assertEqual(barrier.call_count, 8)

    def test_training_selection_and_report(self):
        x, y = synthetic(50)
        x = x.float()/255
        selected, trials = choose_config(x[:30], y[:30], x[30:40], y[30:40], 0, 'speed')
        self.assertEqual(len(trials), 4)
        points, memory, numbers = run_train(x[:40], y[:40], x[40:], y[40:], 0, selected, 'frontier')
        self.assertEqual(points[-1]['examples'], 40)
        self.assertEqual(points[-1]['test_accuracy'], 1.)
        self.assertGreater(memory, 0)
        record = {'model':'knn', 'arm':'full', 'mode':'frontier', 'seed':0, 'device':'cpu', 'config':selected,
                  'validation_trials':trials, 'state_bytes':memory, 'state_numbers':numbers, 'checkpoints':points,
                  'platform': 'synthetic CPU', 'torch_version': torch.__version__,
                  'train_count': 40, 'validation_count': 10, 'test_count': 10,
                  'validation_split_seed':1729, 'gradient_trained_parameters': 0}
        with tempfile.TemporaryDirectory() as temp:
            source, dest = Path(temp)/'results.jsonl', Path(temp)/'REPORT_MNIST.md'
            source.write_text(json.dumps(record)+'\n')
            write_report(source, dest)
            self.assertIn('No full-size Tron speed run reached 99.33%', dest.read_text())
            self.assertIn('kNN episodic baseline', dest.read_text())
            self.assertIn('Inference ms / 10k', dest.read_text())


if __name__ == '__main__':
    unittest.main()
