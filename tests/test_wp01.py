import math
import unittest
from unittest import mock

import torch

from tron3 import delta as delta_mod
from tron3.delta import Delta, correct
from tron3.interfaces import Bank, Features, Read, Settings

LEAK = 0.9999


def _winner(scores):
    p = (4 * scores).softmax(-1)
    hard = torch.zeros_like(p).scatter_(-1, p.argmax(-1, keepdim=True), 1.0)
    return hard + (p - p.detach())


def _scalar_reference(address, value, rate, initial):
    a = address.float().tolist()
    v = value.float().tolist()
    r = rate.float().tolist()
    f = initial.float().tolist()
    t_len, b_len, k_len = len(a), len(a[0]), len(a[0][0])
    v_len = len(v[0][0])
    out = [
        [[[0.0] * v_len for _ in range(k_len)] for _ in range(b_len)]
        for _ in range(t_len)
    ]
    for t in range(t_len):
        for b in range(b_len):
            norm = math.sqrt(sum(x * x for x in v[t][b]))
            denom = max(norm, 1e-6)
            unit = [x / denom for x in v[t][b]]
            gain = max(0.0, min(1.0, r[t][b][0]))
            for k in range(k_len):
                g = gain * a[t][b][k]
                for j in range(v_len):
                    f[b][k][j] = (
                        LEAK * (1.0 - g) * f[b][k][j] + g * unit[j]
                    )
                    out[t][b][k][j] = f[b][k][j]
    return torch.tensor(out)


def _vector_reference(address, value, rate, initial):
    address = address.float()
    value = value.float()
    rate = rate.float().clamp(0.0, 1.0)
    initial = initial.float()
    v = value / value.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    g = rate * address
    f = initial
    out = []
    for t in range(address.shape[0]):
        gt = g[t].unsqueeze(-1)
        f = LEAK * (1.0 - gt) * f + gt * v[t].unsqueeze(-2)
        out.append(f)
    return torch.stack(out, dim=0)


def _onehot(rows, k=4, b=1):
    out = torch.zeros(len(rows), b, k)
    for t, row in enumerate(rows):
        if row is not None:
            out[t, :, row] = 1.0
    return out


def _make_features(t_len=12, b_len=2, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    scores = torch.randn(t_len, b_len, 16, generator=g)
    address = _winner(scores)
    write = torch.cat([torch.zeros_like(address[:1]), address[:-1]], 0)
    key = torch.nn.functional.normalize(
        torch.randn(t_len, b_len, 8, generator=g), dim=-1
    )
    lag = torch.cat([torch.zeros_like(key[:1]), key[:-1]], 0)
    value = torch.randn(t_len, b_len, 16, generator=g).tanh()
    error = torch.randn(t_len, b_len, 16, generator=g)
    rate = torch.sigmoid(torch.randn(t_len, b_len, 1, generator=g))
    salience = torch.sigmoid(torch.randn(t_len, b_len, 1, generator=g))
    tensors = [address, write, key, lag, value, error, rate, salience]
    if dtype != torch.float32:
        tensors = [x.to(dtype) for x in tensors]
    return Features(*tensors, None)


def _slice_features(f, start, stop):
    return Features(
        *(x[start:stop] if isinstance(x, torch.Tensor) else x for x in f)
    )


def _lane_features(f, lane):
    return Features(
        *(x[:, lane:lane + 1] if isinstance(x, torch.Tensor) else x for x in f)
    )


def _cast_features(f, dtype):
    return Features(
        *(x.to(dtype) if isinstance(x, torch.Tensor) else x for x in f)
    )


def _unit_initial(b_len, k=16, v=16, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(b_len, k, v, generator=g)
    return torch.nn.functional.normalize(raw, dim=-1) * scale


class TestCorrect(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_matches_scalar_recurrence_with_nonzero_start(self):
        t_len, b_len, k_len, v_len = 5, 2, 3, 2
        rows = [[0, None], [2, 1], [1, 0], [None, 2], [2, 1]]
        address = torch.zeros(t_len, b_len, k_len)
        for t, pair in enumerate(rows):
            for b, row in enumerate(pair):
                if row is not None:
                    address[t, b, row] = 1.0
        value = torch.tensor(
            [
                [[1.0, -2.0], [0.5, 0.5]],
                [[0.0, 0.0], [-1.0, 3.0]],
                [[2.0, 1.0], [0.0, 4.0]],
                [[1.0, 1.0], [-2.0, 0.0]],
                [[0.3, -0.7], [1.5, -0.5]],
            ]
        )
        rate = torch.tensor(
            [[[0.25], [0.9]], [[0.5], [0.1]], [[0.75], [0.0]],
             [[1.0], [0.33]], [[0.4], [0.6]]]
        )
        initial = _unit_initial(b_len, k_len, v_len, seed=3, scale=0.8)
        self.assertGreater(initial.abs().sum(), 0)
        got = correct(address, value, rate, initial)
        ref = _scalar_reference(address, value, rate, initial)
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            got, _vector_reference(address, value, rate, initial),
            atol=1e-6, rtol=1e-5,
        )
        self.assertEqual(got.shape, (t_len, b_len, k_len, v_len))
        self.assertEqual(got.dtype, torch.float32)

    def test_complete_replacement_and_unrelated_row_decay(self):
        b_len, k_len, v_len, t_len = 2, 4, 3, 2
        address = _onehot([1, 3], k=k_len, b=b_len)
        value = torch.tensor(
            [
                [[1.5, -2.0, 0.5], [-3.0, 1.0, 2.0]],
                [[0.25, 4.0, -1.0], [2.0, -2.0, 0.75]],
            ]
        )
        rate = torch.ones(t_len, b_len, 1)
        initial = _unit_initial(b_len, k_len, v_len, seed=4, scale=0.9)
        got = correct(address, value, rate, initial)
        unit = value / value.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        for b in range(b_len):
            torch.testing.assert_close(got[0, b, 1], unit[0, b])
            torch.testing.assert_close(got[1, b, 3], unit[1, b])
            torch.testing.assert_close(
                got[0, b, 0], LEAK * initial[b, 0], atol=1e-7, rtol=1e-6
            )
            torch.testing.assert_close(
                got[1, b, 0], LEAK * got[0, b, 0], atol=1e-7, rtol=1e-6
            )
            torch.testing.assert_close(
                got[1, b, 1], LEAK * got[0, b, 1], atol=1e-7, rtol=1e-6
            )
            torch.testing.assert_close(
                got[1, b, 2], LEAK * got[0, b, 2], atol=1e-7, rtol=1e-6
            )

    def test_rate_clamping_and_zero_cue(self):
        t_len, b_len, k_len, v_len = 2, 1, 3, 2
        address = _onehot([0, 1], k=k_len, b=b_len)
        value = torch.tensor([[[2.0, -1.0]], [[1.0, 3.0]]])
        rate = torch.tensor([[[1.5]], [[-0.5]]])
        initial = _unit_initial(b_len, k_len, v_len, seed=5, scale=0.7)
        got = correct(address, value, rate, initial)
        unit = value / value.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        torch.testing.assert_close(got[0, 0, 0], unit[0, 0])
        torch.testing.assert_close(
            got[1], LEAK * got[0], atol=1e-7, rtol=1e-6
        )
        zero_address = torch.zeros(t_len, b_len, k_len)
        got_zero = correct(zero_address, value, torch.ones_like(rate), initial)
        expected = initial * LEAK
        torch.testing.assert_close(
            got_zero[0], expected, atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(
            got_zero[1], expected * LEAK, atol=1e-7, rtol=1e-6
        )

    def test_zero_cue_and_zero_vector(self):
        b_len, k_len, v_len = 2, 3, 4
        initial = _unit_initial(b_len, k_len, v_len, seed=6, scale=1.0)
        zero_address = torch.zeros(2, b_len, k_len)
        value = torch.randn(2, b_len, v_len, generator=torch.Generator().manual_seed(1))
        rate = torch.ones(2, b_len, 1)
        got = correct(zero_address, value, rate, initial)
        torch.testing.assert_close(
            got[0], LEAK * initial, atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(
            got[1], LEAK * got[0], atol=1e-7, rtol=1e-6
        )

        address = _onehot([1, 1], k=k_len, b=b_len)
        zero_value = torch.zeros(2, b_len, v_len, requires_grad=True)
        got_zero = correct(address, zero_value, rate, initial)
        self.assertTrue(torch.isfinite(got_zero).all())
        torch.testing.assert_close(
            got_zero[0, :, 1], torch.zeros(b_len, v_len), atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(
            got_zero[1, :, 1], torch.zeros(b_len, v_len), atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(
            got_zero[0, :, 0], LEAK * initial[:, 0], atol=1e-7, rtol=1e-6
        )
        got_zero.sum().backward()
        self.assertIsNotNone(zero_value.grad)
        self.assertTrue(torch.isfinite(zero_value.grad).all())

        tiny = torch.full((2, b_len, v_len), 1e-9)
        got_tiny = correct(address, tiny, rate, initial)
        self.assertTrue(torch.isfinite(got_tiny).all())
        self.assertLessEqual(
            got_tiny.norm(dim=-1).max().item(), 1.0 + 1e-5
        )

    def test_alternating_writes(self):
        t_len, b_len, k_len, v_len = 8, 1, 2, 2
        address = _onehot([0, 1, 0, 1, 0, 1, 0, 1], k=k_len, b=b_len)
        value = torch.tensor(
            [
                [[1.0, 0.0]],
                [[0.0, 1.0]],
                [[-1.0, 0.0]],
                [[0.0, -1.0]],
                [[1.0, 1.0]],
                [[1.0, -1.0]],
                [[0.5, 2.0]],
                [[-2.0, 0.5]],
            ]
        )
        rate = torch.tensor(
            [[[0.6]], [[1.0]], [[0.2]], [[0.8]],
             [[0.4]], [[0.9]], [[0.0]], [[0.7]]]
        )
        initial = _unit_initial(b_len, k_len, v_len, seed=7, scale=0.8)
        got = correct(address, value, rate, initial)
        ref = _scalar_reference(address, value, rate, initial)
        torch.testing.assert_close(got, ref, atol=1e-6, rtol=1e-5)

    def test_norm_bound_with_varied_gains_and_vectors(self):
        t_len, b_len, k_len, v_len = 24, 2, 5, 4
        g = torch.Generator().manual_seed(8)
        scores = torch.randn(t_len, b_len, k_len, generator=g)
        address = _winner(scores)
        address[::5] = 0.0
        value = torch.randn(t_len, b_len, v_len, generator=g) * 4.0
        value[3] = 0.0
        rate = torch.randn(t_len, b_len, 1, generator=g) * 1.5
        initial = _unit_initial(b_len, k_len, v_len, seed=9, scale=1.0)
        initial[0, 0] = 0.0
        got = correct(address, value, rate, initial)
        self.assertTrue(torch.isfinite(got).all())
        self.assertLessEqual(
            got.norm(dim=-1).max().item(), 1.0 + 1e-5
        )
        # Every step is convex: rows never exceed the unit bound.
        torch.testing.assert_close(
            got, _vector_reference(address, value, rate, initial),
            atol=1e-5, rtol=1e-5,
        )

    def test_gradients_rate_value_address_and_initial(self):
        t_len, b_len, k_len, v_len = 6, 2, 4, 3
        g = torch.Generator().manual_seed(10)
        scores = torch.randn(t_len, b_len, k_len, generator=g, requires_grad=True)
        address = _winner(scores)
        address.retain_grad()
        value = torch.randn(t_len, b_len, v_len, generator=g, requires_grad=True)
        rate = torch.rand(t_len, b_len, 1, generator=g, requires_grad=True)
        initial = _unit_initial(b_len, k_len, v_len, seed=11).requires_grad_(True)
        out = correct(address, value, rate, initial)
        weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(12))
        (out * weights).sum().backward()
        for name, tensor in (
            ("address", address),
            ("scores", scores),
            ("value", value),
            ("rate", rate),
            ("initial", initial),
        ):
            self.assertIsNotNone(tensor.grad, name)
            self.assertTrue(torch.isfinite(tensor.grad).all(), name)
            self.assertGreater(tensor.grad.abs().sum().item(), 0.0, name)

    def test_chunk_limit_and_gradients_through_each_call(self):
        t_len, b_len, k_len, v_len = 260, 1, 2, 3
        g = torch.Generator().manual_seed(13)
        scores = torch.randn(t_len, b_len, k_len, generator=g)
        base_address = _winner(scores)
        base_value = torch.randn(t_len, b_len, v_len, generator=g)
        base_rate = torch.rand(t_len, b_len, 1, generator=g)
        base_initial = _unit_initial(b_len, k_len, v_len, seed=14, scale=0.9)

        def leaves():
            return (
                base_address.detach().clone().requires_grad_(True),
                base_value.detach().clone().requires_grad_(True),
                base_rate.detach().clone().requires_grad_(True),
                base_initial.detach().clone().requires_grad_(True),
            )

        a, v, r, init = leaves()
        real_advance = delta_mod.advance
        sizes = []

        def wrapped(keep, add, initial):
            sizes.append(add.shape[0])
            return real_advance(keep, add, initial)

        with mock.patch.object(delta_mod, "advance", new=wrapped):
            got = delta_mod.correct(a, v, r, init)
        self.assertEqual(sizes, [128, 128, 4])
        self.assertTrue(all(size <= 128 for size in sizes))

        a2, v2, r2, init2 = leaves()
        ref = _vector_reference(a2, v2, r2, init2)
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)
        weights = torch.randn(got.shape, generator=torch.Generator().manual_seed(15))
        (got * weights).sum().backward()
        (ref * weights).sum().backward()
        for name, x, y in (
            ("address", a, a2),
            ("value", v, v2),
            ("rate", r, r2),
            ("initial", init, init2),
        ):
            self.assertIsNotNone(x.grad, name)
            self.assertTrue(torch.isfinite(x.grad).all(), name)
            self.assertGreater(x.grad.abs().sum().item(), 0.0, name)
            torch.testing.assert_close(x.grad, y.grad, atol=1e-5, rtol=1e-4)


class TestDelta(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_forward_matches_scalar_recurrence_and_stats(self):
        t_len, b_len = 10, 2
        f = _make_features(t_len, b_len, seed=21)
        initial = _unit_initial(b_len, 16, 16, seed=22, scale=0.85)
        state = {"fast": initial}
        before_f = tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in f)
        before_initial = initial.clone()
        before_state_keys = set(state)
        delta = Delta(Settings())
        self.assertEqual(sum(p.numel() for p in delta.parameters()), 0)

        read = delta(f, state)
        self.assertIsInstance(read, Read)
        self.assertIsNone(read.bank)
        self.assertEqual(read.value.shape, (t_len, b_len, 16))
        self.assertEqual(read.value.dtype, torch.float32)

        history = _scalar_reference(f.write, f.value, f.rate, initial)
        prior = torch.cat([initial[None], history[:-1]], 0)
        expected = (f.address.unsqueeze(-1) * prior).sum(-2)
        torch.testing.assert_close(read.value, expected, atol=2e-5, rtol=2e-5)
        # Explicit read-before-write at the first tick uses the nonzero start.
        for b in range(b_len):
            row = int(f.address[0, b].argmax())
            torch.testing.assert_close(
                read.value[0, b], initial[b, row], atol=1e-6, rtol=1e-5
            )

        self.assertEqual(set(read.tail), {"fast"})
        tail = read.tail["fast"]
        self.assertEqual(tail.shape, (b_len, 16, 16))
        self.assertEqual(tail.dtype, torch.float32)
        self.assertTrue(tail.is_contiguous())
        self.assertFalse(tail.requires_grad)
        self.assertIsNone(tail.grad_fn)
        torch.testing.assert_close(tail, history[-1], atol=2e-5, rtol=2e-5)

        self.assertEqual(set(read.stats), {"delta_mass", "delta_change"})
        for name, value in read.stats.items():
            self.assertEqual(value.ndim, 0, name)
            self.assertEqual(value.device, f.value.device, name)
            self.assertEqual(value.dtype, torch.float32, name)
            self.assertFalse(value.requires_grad, name)
            self.assertTrue(torch.isfinite(value).all(), name)
        g = f.rate.clamp(0.0, 1.0) * f.write
        torch.testing.assert_close(
            read.stats["delta_mass"], g.sum(), atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            read.stats["delta_change"], (history - prior).abs().sum(),
            atol=1e-3, rtol=1e-4,
        )

        for old, new in zip(before_f, f):
            if isinstance(old, torch.Tensor):
                self.assertTrue(torch.equal(old, new))
        self.assertTrue(torch.equal(before_initial, state["fast"]))
        self.assertEqual(set(state), before_state_keys)

    def test_empty_state_means_zeros_on_value_device(self):
        t_len, b_len = 6, 2
        f = _make_features(t_len, b_len, seed=23)
        delta = Delta(Settings())
        empty = {}
        r_empty = delta(f, empty)
        r_none = delta(f, None)
        r_zero = delta(f, {"fast": torch.zeros(b_len, 16, 16)})
        self.assertEqual(empty, {})
        for other in (r_none, r_zero):
            torch.testing.assert_close(r_empty.value, other.value, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(
                r_empty.tail["fast"], other.tail["fast"], atol=1e-7, rtol=1e-6
            )
            for name in ("delta_mass", "delta_change"):
                torch.testing.assert_close(
                    r_empty.stats[name], other.stats[name],
                    atol=1e-6, rtol=1e-6,
                )
        self.assertEqual(r_empty.value.dtype, torch.float32)
        self.assertEqual(r_empty.value.device, f.value.device)
        self.assertEqual(r_empty.value[0].abs().sum().item(), 0.0)

    def test_whole_vs_uneven_splits_with_state(self):
        t_len, b_len = 37, 2
        f = _make_features(t_len, b_len, seed=24)
        initial = _unit_initial(b_len, 16, 16, seed=25, scale=0.8)
        delta = Delta(Settings())
        whole = delta(f, {"fast": initial})

        cuts = [0, 5, 6, 15, 22, 37]
        state = {"fast": initial.clone()}
        values = []
        mass = torch.zeros(())
        change = torch.zeros(())
        for start, stop in zip(cuts[:-1], cuts[1:]):
            part = delta(_slice_features(f, start, stop), state)
            values.append(part.value)
            state = part.tail
            mass = mass + part.stats["delta_mass"]
            change = change + part.stats["delta_change"]
        joined = torch.cat(values, 0)
        torch.testing.assert_close(joined, whole.value, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(
            state["fast"], whole.tail["fast"], atol=2e-5, rtol=2e-5
        )
        torch.testing.assert_close(mass, whole.stats["delta_mass"], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            change, whole.stats["delta_change"], atol=1e-3, rtol=1e-4
        )

    def test_prefix_causality_and_read_before_write(self):
        t_len, b_len = 16, 2
        f = _make_features(t_len, b_len, seed=26)
        initial = _unit_initial(b_len, 16, 16, seed=27, scale=0.9)
        delta = Delta(Settings())
        full = delta(f, {"fast": initial})
        cut = 8
        prefix = delta(_slice_features(f, 0, cut), {"fast": initial})
        torch.testing.assert_close(
            prefix.value, full.value[:cut], atol=1e-6, rtol=1e-5
        )

        future_scores = torch.randn(
            t_len - cut, b_len, 16,
            generator=torch.Generator().manual_seed(999),
        )
        future_addr = _winner(future_scores)
        future_write = torch.cat(
            [future_addr[:1], future_addr[:-1]], 0
        )
        address = torch.cat([f.address[:cut], future_addr], 0)
        write = torch.cat([f.write[:cut], future_write], 0)
        value = torch.cat([f.value[:cut], -f.value[cut:]], 0)
        rate = torch.cat([f.rate[:cut], 1.0 - f.rate[cut:]], 0)
        perturbed = f._replace(address=address, write=write, value=value, rate=rate)
        changed = delta(perturbed, {"fast": initial})
        torch.testing.assert_close(
            changed.value[:cut], full.value[:cut], atol=1e-6, rtol=1e-5
        )
        self.assertGreater(
            (changed.value[cut:] - full.value[cut:]).abs().max().item(), 1e-4
        )

        # Explicit read-before-write with replacement values at gain one.
        t2, b2 = 2, 1
        address = _onehot([0, 0], k=16, b=b2)
        write = _onehot([0, 0], k=16, b=b2)
        value = torch.zeros(t2, b2, 16)
        value[0, 0, 0] = 1.0
        value[1, 0, 1] = 1.0
        rate = torch.ones(t2, b2, 1)
        init2 = _unit_initial(b2, 16, 16, seed=28, scale=0.6)
        feats = Features(
            address, write, torch.zeros(t2, b2, 8), torch.zeros(t2, b2, 8),
            value, value.clone(), rate, torch.zeros(t2, b2, 1), None,
        )
        r2 = delta(feats, {"fast": init2})
        torch.testing.assert_close(r2.value[0, 0], init2[0, 0])
        torch.testing.assert_close(
            r2.value[1, 0], torch.eye(16)[0], atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            r2.tail["fast"][0, 0], torch.eye(16)[1], atol=1e-6, rtol=1e-5
        )

    def test_alternating_writes_in_forward(self):
        t_len, b_len = 4, 1
        rows = [0, 1, 0, 1]
        address = _onehot(rows, k=16, b=b_len)
        write = address.clone()
        value = torch.zeros(t_len, b_len, 16)
        for t, j in enumerate((2, 5, 7, 11)):
            value[t, 0, j] = 1.0
        rate = torch.ones(t_len, b_len, 1)
        initial = _unit_initial(b_len, 16, 16, seed=29, scale=0.7)
        f = Features(
            address, write, torch.zeros(t_len, b_len, 8),
            torch.zeros(t_len, b_len, 8), value, value.clone(), rate,
            torch.zeros(t_len, b_len, 1), None,
        )
        r = Delta(Settings())(f, {"fast": initial})
        torch.testing.assert_close(r.value[0, 0], initial[0, 0])
        torch.testing.assert_close(
            r.value[1, 0], LEAK * initial[0, 1], atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(
            r.value[2, 0], LEAK * torch.eye(16)[2], atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            r.value[3, 0], LEAK * torch.eye(16)[5], atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            r.tail["fast"][0, 0], LEAK * torch.eye(16)[7],
            atol=1e-6, rtol=1e-5,
        )
        torch.testing.assert_close(r.tail["fast"][0, 1], torch.eye(16)[11])
        torch.testing.assert_close(
            r.tail["fast"][0, 2], LEAK**4 * initial[0, 2],
            atol=1e-7, rtol=1e-6,
        )

    def test_independent_lanes(self):
        t_len, b_len = 12, 2
        f = _make_features(t_len, b_len, seed=30)
        initial = _unit_initial(b_len, 16, 16, seed=31, scale=0.9)
        delta = Delta(Settings())
        batched = delta(f, {"fast": initial})
        lanes = []
        stats_sum = {"delta_mass": torch.zeros(()), "delta_change": torch.zeros(())}
        for lane in range(b_len):
            part = delta(
                _lane_features(f, lane), {"fast": initial[lane:lane + 1]}
            )
            lanes.append(part)
            torch.testing.assert_close(
                batched.value[:, lane:lane + 1], part.value,
                atol=1e-6, rtol=1e-5,
            )
            torch.testing.assert_close(
                batched.tail["fast"][lane:lane + 1], part.tail["fast"],
                atol=1e-6, rtol=1e-5,
            )
            for name in stats_sum:
                stats_sum[name] = stats_sum[name] + part.stats[name]
        for name in stats_sum:
            torch.testing.assert_close(
                stats_sum[name], batched.stats[name], atol=1e-4, rtol=1e-4
            )

        # Perturb one lane only; the other lane must be bit-for-bit unaffected.
        value = f.value.clone()
        rate = f.rate.clone()
        value[:, 1] = -value[:, 1]
        rate[:, 1] = 1.0 - rate[:, 1]
        init2 = initial.clone()
        init2[1] = -init2[1]
        perturbed = delta(
            f._replace(value=value, rate=rate), {"fast": init2}
        )
        torch.testing.assert_close(
            perturbed.value[:, 0], batched.value[:, 0], atol=1e-7, rtol=1e-6
        )
        torch.testing.assert_close(
            perturbed.tail["fast"][0], batched.tail["fast"][0],
            atol=1e-7, rtol=1e-6,
        )

    def test_forward_gradients_finite(self):
        t_len, b_len = 10, 2
        g = torch.Generator().manual_seed(32)
        scores = torch.randn(t_len, b_len, 16, generator=g, requires_grad=True)
        address = _winner(scores)
        address.retain_grad()
        write = torch.cat(
            [torch.zeros_like(address[:1]), address[:-1]], 0
        ).detach().requires_grad_(True)
        value = torch.randn(t_len, b_len, 16, generator=g).tanh().requires_grad_(True)
        rate = torch.sigmoid(torch.randn(t_len, b_len, 1, generator=g)).requires_grad_(True)
        initial = _unit_initial(b_len, 16, 16, seed=33).requires_grad_(True)
        f = Features(
            address, write, torch.zeros(t_len, b_len, 8),
            torch.zeros(t_len, b_len, 8), value, value.detach().clone(), rate,
            torch.zeros(t_len, b_len, 1), None,
        )
        r = Delta(Settings())(f, {"fast": initial})
        self.assertTrue(r.value.requires_grad)
        weights = torch.randn(
            r.value.shape, generator=torch.Generator().manual_seed(34)
        )
        (r.value * weights).sum().backward()
        for name, tensor in (
            ("address", address),
            ("scores", scores),
            ("write", write),
            ("value", value),
            ("rate", rate),
            ("initial", initial),
        ):
            self.assertIsNotNone(tensor.grad, name)
            self.assertTrue(torch.isfinite(tensor.grad).all(), name)
            self.assertGreater(tensor.grad.abs().sum().item(), 0.0, name)
        self.assertFalse(r.tail["fast"].requires_grad)
        for stat in r.stats.values():
            self.assertFalse(stat.requires_grad)

    def test_cpu_bf16_inputs_cast_to_fp32(self):
        t_len, b_len = 8, 2
        f = _make_features(t_len, b_len, seed=35)
        f_bf = _cast_features(f, torch.bfloat16)
        delta = Delta(Settings())
        initial = _unit_initial(b_len, 16, 16, seed=36, scale=0.8)
        got = delta(f_bf, {"fast": initial.to(torch.bfloat16)})
        expected = delta(
            _cast_features(f_bf, torch.float32),
            {"fast": initial.to(torch.bfloat16).float()},
        )
        self.assertEqual(got.value.dtype, torch.float32)
        self.assertEqual(got.tail["fast"].dtype, torch.float32)
        for stat in got.stats.values():
            self.assertEqual(stat.dtype, torch.float32)
        torch.testing.assert_close(got.value, expected.value, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            got.tail["fast"], expected.tail["fast"], atol=1e-6, rtol=1e-5
        )
        self.assertTrue(torch.isfinite(got.value).all())

        a = torch.eye(3)[[0, 1, 0], None].to(torch.bfloat16)
        v = torch.tensor([[[1.0, -2.0]], [[0.5, 0.25]], [[-1.0, 1.0]]]).to(torch.bfloat16)
        r = torch.tensor([[[0.5]], [[1.0]], [[0.25]]]).to(torch.bfloat16)
        init = _unit_initial(1, 3, 2, seed=37, scale=0.7).to(torch.bfloat16)
        out_bf = correct(a, v, r, init)
        out_fp = correct(a.float(), v.float(), r.float(), init.float())
        self.assertEqual(out_bf.dtype, torch.float32)
        torch.testing.assert_close(out_bf, out_fp, atol=1e-6, rtol=1e-5)

    def test_zero_cue_and_zero_vector_forward(self):
        t_len, b_len = 5, 2
        f = _make_features(t_len, b_len, seed=38)
        initial = _unit_initial(b_len, 16, 16, seed=39, scale=1.0)
        delta = Delta(Settings())

        zero_cue = delta(f._replace(address=torch.zeros_like(f.address)), {"fast": initial})
        self.assertEqual(zero_cue.value.abs().sum().item(), 0.0)
        self.assertTrue(torch.isfinite(zero_cue.tail["fast"]).all())

        zero_vec = delta(f._replace(value=torch.zeros_like(f.value)), {"fast": initial})
        self.assertTrue(torch.isfinite(zero_vec.value).all())
        self.assertTrue(torch.isfinite(zero_vec.tail["fast"]).all())
        self.assertLessEqual(
            zero_vec.tail["fast"].norm(dim=-1).max().item(), 1.0 + 1e-5
        )

    def test_bounded_detached_storage_and_bank_unused(self):
        b_len = 2
        initial = _unit_initial(b_len, 16, 16, seed=40, scale=1.0)
        delta = Delta(Settings())
        short = _make_features(5, b_len, seed=41)
        long = _make_features(200, b_len, seed=42)
        r_short = delta(short, {"fast": initial})
        r_long = delta(long, {"fast": initial})
        for r in (r_short, r_long):
            tail = r.tail["fast"]
            self.assertEqual(set(r.tail), {"fast"})
            self.assertEqual(tail.shape, (b_len, 16, 16))
            self.assertEqual(tail.numel(), b_len * 16 * 16)
            self.assertEqual(tail.untyped_storage().nbytes(), tail.numel() * 4)
            self.assertTrue(tail.is_contiguous())
            self.assertFalse(tail.requires_grad)
            self.assertLessEqual(tail.norm(dim=-1).max().item(), 1.0 + 1e-5)
            for stat in r.stats.values():
                self.assertEqual(stat.ndim, 0)
                self.assertEqual(stat.device, short.value.device)
                self.assertFalse(stat.requires_grad)

        t_len = 5
        bank = Bank(
            slots=torch.randn(t_len, b_len, 16, 41),
            stamp=torch.zeros(t_len, b_len, 16, dtype=torch.int64),
            now=torch.ones(t_len, b_len, 1, dtype=torch.int64),
        )
        slots_before = bank.slots.clone()
        stamp_before = bank.stamp.clone()
        now_before = bank.now.clone()
        with_bank = delta(short, {"fast": initial}, bank)
        no_bank = delta(short, {"fast": initial})
        torch.testing.assert_close(with_bank.value, no_bank.value)
        torch.testing.assert_close(
            with_bank.tail["fast"], no_bank.tail["fast"]
        )
        self.assertIsNone(with_bank.bank)
        self.assertTrue(torch.equal(bank.slots, slots_before))
        self.assertTrue(torch.equal(bank.stamp, stamp_before))
        self.assertTrue(torch.equal(bank.now, now_before))


if __name__ == "__main__":
    unittest.main()
