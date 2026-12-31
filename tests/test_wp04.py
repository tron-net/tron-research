import unittest

import torch

from tron3.interfaces import Bank, Features
from tron3.model import Settings, winner
from tron3.sleep import Sleep


def make_features(t, b, address=None, value=None, dtype=torch.float32):
    if address is None:
        address = torch.zeros(t, b, 16, dtype=dtype)
        address[..., 0] = 1.0
    else:
        address = address.to(dtype=dtype)
    if value is None:
        value = torch.zeros(t, b, 16, dtype=dtype)
    else:
        value = value.to(dtype=dtype)
    z16 = lambda: torch.zeros(t, b, 16, dtype=dtype)
    z8 = lambda: torch.zeros(t, b, 8, dtype=dtype)
    z1 = lambda: torch.zeros(t, b, 1, dtype=dtype)
    return Features(
        address=address,
        write=z16(),
        key=z8(),
        lag=z8(),
        value=value,
        error=z16(),
        rate=z1(),
        salience=z1(),
        reward=None,
    )


def make_bank(values, salience=None, stamp=None, now=None, dtype=torch.float32):
    t, b = values.shape[:2]
    if salience is None:
        salience = torch.zeros(t, b, 16, dtype=dtype)
    if stamp is None:
        stamp = torch.ones(t, b, 16, dtype=torch.int64)
    if now is None:
        now = (
            torch.arange(1, t + 1, dtype=torch.int64).view(t, 1, 1)
            + torch.zeros(1, b, 1, dtype=torch.int64)
        )
    slots = torch.zeros(t, b, 16, 41, dtype=dtype)
    slots[..., 8:24] = values.to(dtype)
    slots[..., 40:41] = salience.unsqueeze(-1).to(dtype)
    return Bank(
        slots=slots,
        stamp=stamp.to(torch.int64).clone(),
        now=now.to(torch.int64).clone(),
    )


def one_hot(indices, n=16):
    out = torch.zeros(*indices.shape, n)
    out.scatter_(-1, indices.unsqueeze(-1), 1.0)
    return out


def slice_features(f, start, stop):
    return Features(
        *(x[start:stop] if torch.is_tensor(x) else None for x in f)
    )


def slice_bank(bank, start, stop):
    return Bank(bank.slots[start:stop], bank.stamp[start:stop], bank.now[start:stop])


def manual_reference(now, values, salience, stamp, address, init_i, init_s, protection=1.0):
    t, b = values.shape[:2]
    i_state = init_i.clone()
    s_state = init_s.clone()
    reads, replays, change, mass = [], 0.0, 0.0, 0.0
    for k in range(t):
        reads.append((address[k].unsqueeze(-1) * s_state).sum(-2))
        valid = stamp[k] > 0
        valid_f = valid.to(torch.float32)
        priority = salience[k].squeeze(-1) * valid_f
        scores = priority.masked_fill(~valid, -1e6)
        boundary = ((now[k] - 1) % 16 == 0).to(torch.float32)
        r = winner(scores) * valid_f * boundary
        prior_i = i_state
        a = 0.25 * r / (1 + protection * prior_i)
        s_new = (1 - a[..., None]) * s_state + a[..., None] * values[k]
        change = change + (s_new - s_state).abs().sum()
        mass = mass + (r * prior_i).sum()
        replays = replays + r.sum()
        s_state = s_new
        i_state = 0.999 * i_state + r * priority
    return torch.stack(reads, 0), i_state, s_state, replays, change, mass


class TestSleep(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.sleep = Sleep(Settings())

    def test_constructor_requires_bank_and_has_no_parameters(self):
        self.assertIs(type(self.sleep.protection), float)
        self.assertEqual(self.sleep.protection, 1.0)
        self.assertEqual(list(self.sleep.parameters()), [])
        self.assertEqual(list(self.sleep.buffers()), [])
        self.assertEqual(self.sleep.state_dict(), {})
        f = make_features(1, 1)
        bank = make_bank(torch.zeros(1, 1, 16, 16), now=torch.ones(1, 1, 1, dtype=torch.int64))
        with self.assertRaises(ValueError):
            self.sleep(f, {}, None)
        out = self.sleep(f, {}, bank)
        self.assertEqual(tuple(out.value.shape), (1, 1, 16))

    def test_empty_bank_and_empty_state_no_ops(self):
        t, b = 16, 2
        values = torch.randn(t, b, 16, 16)
        salience = torch.ones(t, b, 16) * 7
        stamp = torch.zeros(t, b, 16, dtype=torch.int64)
        now = torch.arange(1, t + 1, dtype=torch.int64).view(t, 1, 1).expand(t, b, 1).clone()
        bank = make_bank(values, salience, stamp, now)
        address = one_hot(torch.zeros(t, b, dtype=torch.int64))
        f = make_features(t, b, address=address, value=torch.randn(t, b, 16))
        out = self.sleep(f, {}, bank)
        self.assertTrue(torch.equal(out.value, torch.zeros(t, b, 16)))
        self.assertTrue(torch.equal(out.tail["slow"], torch.zeros(b, 16, 16)))
        self.assertTrue(torch.equal(out.tail["importance"], torch.zeros(b, 16)))
        for key in ("replays", "slow_change", "protected_mass"):
            self.assertEqual(out.stats[key].item(), 0.0)
        init_s = torch.randn(b, 16, 16)
        init_i = torch.rand(b, 16)
        out = self.sleep(f, {"importance": init_i, "slow": init_s}, bank)
        torch.testing.assert_close(out.tail["slow"], init_s, atol=0, rtol=0)
        torch.testing.assert_close(out.tail["importance"], init_i * (0.999**t), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out.value, (address.unsqueeze(-1) * init_s).sum(-2))
        self.assertEqual(out.stats["replays"].item(), 0.0)

    def test_nonboundary_no_slow_update_and_read_before_write(self):
        t, b = 15, 2
        now = (torch.arange(2, t + 2, dtype=torch.int64).view(t, 1, 1)).expand(t, b, 1).clone()
        values = torch.randn(t, b, 16, 16)
        salience = torch.ones(t, b, 16) * 0.7
        stamp = torch.ones(t, b, 16, dtype=torch.int64)
        bank = make_bank(values, salience, stamp, now)
        address = one_hot(torch.randint(0, 16, (t, b)))
        f = make_features(t, b, address=address, value=torch.randn(t, b, 16))
        init_s = torch.randn(b, 16, 16)
        init_i = torch.rand(b, 16)
        out = self.sleep(f, {"importance": init_i, "slow": init_s}, bank)
        expected = (address.unsqueeze(-1) * init_s).sum(-2)
        torch.testing.assert_close(out.value, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out.tail["slow"], init_s, atol=0, rtol=0)
        torch.testing.assert_close(out.tail["importance"], init_i * (0.999**t), atol=1e-6, rtol=1e-6)
        for key in ("replays", "slow_change", "protected_mass"):
            self.assertEqual(out.stats[key].item(), 0.0)

    def test_priority_selection_ignores_invalid_high_scores(self):
        values = torch.arange(1, 17, dtype=torch.float32).repeat(16, 1).view(1, 1, 16, 16).clone()
        salience = torch.zeros(1, 1, 16)
        stamp = torch.zeros(1, 1, 16, dtype=torch.int64)
        salience[0, 0, 2] = 0.3
        stamp[0, 0, 2] = 4
        salience[0, 0, 7] = 0.7
        stamp[0, 0, 7] = 9
        salience[0, 0, 0] = 1e4
        salience[0, 0, 15] = 5e3
        now = torch.ones(1, 1, 1, dtype=torch.int64)
        bank = make_bank(values, salience, stamp, now)
        f = make_features(1, 1, address=one_hot(torch.zeros(1, 1, dtype=torch.int64)))
        out = self.sleep(f, {}, bank)
        expected = torch.zeros(1, 16, 16)
        expected[0, 7] = 0.25 * values[0, 0, 7]
        torch.testing.assert_close(out.tail["slow"], expected, atol=1e-6, rtol=1e-6)
        self.assertEqual(out.stats["replays"].item(), 1.0)
        self.assertEqual(out.stats["protected_mass"].item(), 0.0)
        self.assertAlmostEqual(
            out.stats["slow_change"].item(), float((0.25 * values[0, 0, 7]).abs().sum()), places=5
        )
        bank2 = make_bank(values, salience, torch.zeros_like(stamp), now)
        out2 = self.sleep(f, {}, bank2)
        self.assertEqual(out2.stats["replays"].item(), 0.0)
        self.assertTrue(torch.equal(out2.tail["slow"], torch.zeros(1, 16, 16)))
        self.assertTrue(torch.equal(out2.value, torch.zeros(1, 1, 16)))

    def test_first_replay_visible_next_tick_only(self):
        t, b = 2, 1
        now = torch.tensor([[[1]], [[2]]], dtype=torch.int64)
        values = torch.zeros(t, b, 16, 16)
        v = torch.arange(1, 17, dtype=torch.float32) / 8
        values[0, 0, 3] = v
        values[1, 0, 3] = torch.full((16,), 99.0)
        salience = torch.zeros(t, b, 16)
        salience[0, 0, 3] = 0.6
        salience[1, 0, 3] = 0.9
        stamp = torch.zeros(t, b, 16, dtype=torch.int64)
        stamp[0, 0, 3] = 1
        stamp[1, 0, 3] = 2
        bank = make_bank(values, salience, stamp, now)
        address = one_hot(torch.tensor([[3], [3]], dtype=torch.int64))
        f = make_features(t, b, address=address, value=torch.randn(t, b, 16))
        out = self.sleep(f, {}, bank)
        torch.testing.assert_close(out.value[0], torch.zeros(1, 16), atol=0, rtol=0)
        torch.testing.assert_close(out.value[1], (0.25 * v).view(1, 16), atol=1e-6, rtol=1e-6)
        expected = torch.zeros(1, 16, 16)
        expected[0, 3] = 0.25 * v
        torch.testing.assert_close(out.tail["slow"], expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(
            out.tail["importance"], torch.tensor([[0.0, 0.0, 0.0, 0.5994, 0.0, 0.0, 0.0, 0.0,
                                                   0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
            atol=1e-6, rtol=1e-6,
        )

    def test_protection_reduces_write_at_equal_error(self):
        values = torch.zeros(1, 1, 16, 16)
        v = torch.linspace(-1, 1, 16)
        values[0, 0, 0] = v
        salience = torch.zeros(1, 1, 16)
        salience[0, 0, 0] = 0.5
        stamp = torch.zeros(1, 1, 16, dtype=torch.int64)
        stamp[0, 0, 0] = 1
        now = torch.ones(1, 1, 1, dtype=torch.int64)
        bank = make_bank(values, salience, stamp, now)
        f = make_features(1, 1, address=one_hot(torch.zeros(1, 1, dtype=torch.int64)))
        init_i = torch.ones(1, 16)
        init_s = torch.randn(1, 16, 16) * 0.2
        results = {}
        for protection in (0.0, 1.0, 3.0):
            self.sleep.protection = protection
            results[protection] = self.sleep(
                f, {"importance": init_i, "slow": init_s}, bank
            )
        for protection, out in results.items():
            a = 0.25 / (1 + protection * init_i[0, 0])
            expected = init_s.clone()
            expected[0, 0] = (1 - a) * init_s[0, 0] + a * v
            torch.testing.assert_close(out.tail["slow"], expected, atol=1e-6, rtol=1e-6)
        c0 = results[0.0].stats["slow_change"].item()
        c1 = results[1.0].stats["slow_change"].item()
        c3 = results[3.0].stats["slow_change"].item()
        self.assertGreater(c0, c1)
        self.assertGreater(c1, c3)
        self.assertGreater(c0, 0.0)

    def test_retention_after_clearing_fast_rows(self):
        values = torch.zeros(1, 1, 16, 16)
        v = torch.arange(16, dtype=torch.float32) / 16
        values[0, 0, 5] = v
        salience = torch.zeros(1, 1, 16)
        salience[0, 0, 5] = 0.8
        stamp = torch.zeros(1, 1, 16, dtype=torch.int64)
        stamp[0, 0, 5] = 1
        now = torch.ones(1, 1, 1, dtype=torch.int64)
        bank = make_bank(values, salience, stamp, now)
        address = one_hot(torch.tensor([[5]], dtype=torch.int64))
        f = make_features(1, 1, address=address, value=torch.randn(1, 1, 16))
        first = self.sleep(f, {}, bank)
        cleared = make_bank(
            torch.zeros_like(values),
            torch.full_like(salience, 100.0),
            torch.zeros_like(stamp),
            torch.tensor([[[17]]], dtype=torch.int64),
        )
        second = self.sleep(f, first.tail, cleared)
        torch.testing.assert_close(second.value[0, 0], first.tail["slow"][0, 5], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(second.tail["slow"], first.tail["slow"], atol=0, rtol=0)
        self.assertEqual(second.stats["replays"].item(), 0.0)

    def test_gradients_to_replayed_values_and_no_mutation(self):
        t, b = 2, 1
        now = torch.tensor([[[1]], [[2]]], dtype=torch.int64)
        base_values = torch.zeros(t, b, 16, 16)
        base_values[0, 0, 4] = torch.linspace(-1, 1, 16)
        base_values[1, 0, 4] = -torch.linspace(-1, 1, 16)
        salience = torch.zeros(t, b, 16)
        salience[0, 0, 4] = 0.8
        salience[1, 0, 4] = 0.2
        stamp = torch.zeros(t, b, 16, dtype=torch.int64)
        stamp[0, 0, 4] = 1
        stamp[1, 0, 4] = 2
        bank = make_bank(base_values, salience, stamp, now)
        bank.slots.requires_grad_(True)
        f = make_features(2, 1, address=one_hot(torch.tensor([[4], [4]], dtype=torch.int64)))
        f.address.requires_grad_(True)
        f.value.requires_grad_(True)
        init_i = torch.rand(b, 16, requires_grad=True)
        init_s = torch.randn(b, 16, 16, requires_grad=True)
        f_before = {name: x.detach().clone() for name, x in f._asdict().items() if torch.is_tensor(x)}
        slots_before = bank.slots.detach().clone()
        stamp_before = bank.stamp.clone()
        now_before = bank.now.clone()
        i_before = init_i.detach().clone()
        s_before = init_s.detach().clone()
        out = self.sleep(f, {"importance": init_i, "slow": init_s}, bank)
        out.value.square().sum().backward()
        self.assertIsNotNone(bank.slots.grad)
        self.assertTrue(torch.isfinite(bank.slots.grad).all())
        self.assertGreater(float(bank.slots.grad[0, 0, 4, 8:24].abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(f.address.grad).all())
        self.assertTrue(torch.isfinite(init_i.grad).all())
        self.assertTrue(torch.isfinite(init_s.grad).all())
        self.assertIsNone(f.value.grad)
        for name, before in f_before.items():
            self.assertTrue(torch.equal(getattr(f, name), before), name)
        self.assertTrue(torch.equal(bank.slots.detach(), slots_before))
        self.assertTrue(torch.equal(bank.stamp, stamp_before))
        self.assertTrue(torch.equal(bank.now, now_before))
        self.assertTrue(torch.equal(init_i.detach(), i_before))
        self.assertTrue(torch.equal(init_s.detach(), s_before))

    def test_whole_equals_uneven_splits_with_state(self):
        t, b = 37, 2
        now = (torch.arange(1, t + 1, dtype=torch.int64).view(t, 1, 1) + 6).expand(t, b, 1).clone()
        values = torch.randn(t, b, 16, 16)
        salience = torch.rand(t, b, 16)
        stamp = (torch.rand(t, b, 16) > 0.35).to(torch.int64) * torch.randint(1, 5, (t, b, 16))
        bank = make_bank(values, salience, stamp, now)
        address = one_hot(torch.randint(0, 16, (t, b)))
        f = make_features(t, b, address=address, value=torch.randn(t, b, 16))
        state0 = {"importance": torch.rand(b, 16), "slow": torch.randn(b, 16, 16)}
        whole = self.sleep(f, state0, bank)
        cuts = [1, 3, 2, 7, 5, 1, 18]
        self.assertEqual(sum(cuts), t)
        state = state0
        pieces = []
        stats = {k: torch.zeros(()) for k in ("replays", "slow_change", "protected_mass")}
        start = 0
        for step in cuts:
            stop = start + step
            out = self.sleep(slice_features(f, start, stop), state, slice_bank(bank, start, stop))
            pieces.append(out.value)
            state = out.tail
            for key in stats:
                stats[key] = stats[key] + out.stats[key]
            start = stop
        torch.testing.assert_close(torch.cat(pieces, 0), whole.value, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(state["importance"], whole.tail["importance"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(state["slow"], whole.tail["slow"], atol=1e-5, rtol=1e-5)
        for key in stats:
            torch.testing.assert_close(stats[key], whole.stats[key], atol=1e-4, rtol=1e-4)

    def test_prefix_causality_and_independent_lanes(self):
        t, b = 24, 3
        now = (torch.arange(1, t + 1, dtype=torch.int64).view(t, 1, 1) + 3).expand(t, b, 1).clone()
        values = torch.randn(t, b, 16, 16)
        salience = torch.rand(t, b, 16)
        stamp = torch.ones(t, b, 16, dtype=torch.int64)
        bank = make_bank(values, salience, stamp, now)
        address = one_hot(torch.randint(0, 16, (t, b)))
        f = make_features(t, b, address=address, value=torch.randn(t, b, 16))
        init = {"importance": torch.rand(b, 16), "slow": torch.randn(b, 16, 16)}
        full = self.sleep(f, init, bank)
        k = 9
        prefix = self.sleep(slice_features(f, 0, k), init, slice_bank(bank, 0, k))
        torch.testing.assert_close(prefix.value, full.value[:k], atol=1e-6, rtol=1e-6)
        values2 = values.clone()
        values2[k:] = values2[k:] * 7 + 3
        salience2 = salience.clone()
        salience2[k:] = -salience2[k:]
        stamp2 = stamp.clone()
        stamp2[k:] = 0
        bank2 = make_bank(values2, salience2, stamp2, now)
        f2 = make_features(
            t, b,
            address=torch.cat((address[:k], one_hot(torch.zeros(t - k, b, dtype=torch.int64))), 0),
            value=torch.cat((f.value[:k], torch.full((t - k, b, 16), 99.0)), 0),
        )
        out2 = self.sleep(f2, init, bank2)
        torch.testing.assert_close(out2.value[:k], full.value[:k], atol=1e-6, rtol=1e-6)
        prefix2 = self.sleep(slice_features(f2, 0, k), init, slice_bank(bank2, 0, k))
        torch.testing.assert_close(prefix2.value, prefix.value, atol=0, rtol=0)
        torch.testing.assert_close(prefix2.tail["slow"], prefix.tail["slow"], atol=0, rtol=0)
        values3 = values.clone()
        values3[:, 1] = -values3[:, 1] * 5
        salience3 = salience.clone()
        salience3[:, 1] = torch.rand_like(salience3[:, 1])
        address3 = address.clone()
        address3[:, 1] = torch.roll(address3[:, 1], 1, dims=-1)
        bank3 = make_bank(values3, salience3, stamp, now)
        f3 = make_features(t, b, address=address3, value=f.value.clone())
        out3 = self.sleep(f3, init, bank3)
        for lane in (0, 2):
            torch.testing.assert_close(out3.value[:, lane], full.value[:, lane], atol=0, rtol=0)
            torch.testing.assert_close(out3.tail["slow"][lane], full.tail["slow"][lane], atol=0, rtol=0)
            torch.testing.assert_close(
                out3.tail["importance"][lane], full.tail["importance"][lane], atol=0, rtol=0
            )
        self.assertGreater((out3.value[:, 1] - full.value[:, 1]).abs().max().item(), 0.0)

    def test_bf16_inputs_cast_to_fp32(self):
        t, b = 17, 2
        now = torch.arange(1, t + 1, dtype=torch.int64).view(t, 1, 1).expand(t, b, 1).clone()
        values = torch.randn(t, b, 16, 16)
        salience = torch.rand(t, b, 16)
        stamp = (torch.rand(t, b, 16) > 0.2).to(torch.int64) * 3
        bank = make_bank(values, salience, stamp, now)
        address = one_hot(torch.randint(0, 16, (t, b)))
        f = make_features(t, b, address=address, value=torch.randn(t, b, 16))
        bank16 = Bank(bank.slots.to(torch.bfloat16), bank.stamp, bank.now)
        f16 = Features(
            *(x.to(torch.bfloat16) if torch.is_tensor(x) else None for x in f)
        )
        state = {"importance": torch.rand(b, 16), "slow": torch.randn(b, 16, 16)}
        out16 = self.sleep(f16, state, bank16)
        self.assertEqual(out16.value.dtype, torch.float32)
        self.assertEqual(tuple(out16.value.shape), (t, b, 16))
        self.assertEqual(out16.tail["importance"].dtype, torch.float32)
        self.assertEqual(out16.tail["slow"].dtype, torch.float32)
        for stat in out16.stats.values():
            self.assertEqual(stat.dtype, torch.float32)
        self.assertTrue(torch.isfinite(out16.value).all())
        self.assertTrue(torch.isfinite(out16.tail["slow"]).all())
        bank_cast = Bank(bank16.slots.float(), bank16.stamp, bank16.now)
        f_cast = Features(
            *(x.float() if torch.is_tensor(x) else None for x in f16)
        )
        out_cast = self.sleep(f_cast, state, bank_cast)
        torch.testing.assert_close(out16.value, out_cast.value, atol=0, rtol=0)
        torch.testing.assert_close(out16.tail["slow"], out_cast.tail["slow"], atol=0, rtol=0)

    def test_clock_offsets_match_reference_and_shift_by_16(self):
        t, b = 25, 1
        values = torch.randn(t, b, 16, 16)
        salience = 0.1 + 0.8 * torch.rand(t, b, 16)
        stamp = (torch.rand(t, b, 16) > 0.45).to(torch.int64) * 2
        address = one_hot(torch.randint(0, 16, (t, b)))
        f = make_features(t, b, address=address, value=torch.randn(t, b, 16))
        init_i = torch.rand(b, 16)
        init_s = torch.randn(b, 16, 16)
        results = {}
        for offset in (1, 2, 7, 16, 17, 23, 33, 39, 100, 103):
            now = (torch.arange(t, dtype=torch.int64).view(t, 1, 1) + offset).expand(t, b, 1).clone()
            bank = make_bank(values, salience, stamp, now)
            out = self.sleep(f, {"importance": init_i, "slow": init_s}, bank)
            ref_val, ref_i, ref_s, rr, rc, rm = manual_reference(
                now, values, salience, stamp, address, init_i, init_s
            )
            torch.testing.assert_close(out.value, ref_val, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out.tail["importance"], ref_i, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out.tail["slow"], ref_s, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out.stats["replays"], rr, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out.stats["slow_change"], rc, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out.stats["protected_mass"], rm, atol=1e-5, rtol=1e-5)
            results[offset] = out
        for shifted in (23, 39, 103):
            torch.testing.assert_close(results[shifted].value, results[7].value, atol=0, rtol=0)
            torch.testing.assert_close(results[shifted].tail["slow"], results[7].tail["slow"], atol=0, rtol=0)
            for key in results[7].stats:
                torch.testing.assert_close(results[shifted].stats[key], results[7].stats[key], atol=0, rtol=0)

    def test_long_sequence_integrator_chunks_and_bounded_tail(self):
        t, b = 260, 2
        now = torch.arange(1, t + 1, dtype=torch.int64).view(t, 1, 1).expand(t, b, 1).clone()
        base = torch.zeros(t, b, 16, 16)
        v = torch.linspace(-1, 1, 16).view(1, 16).expand(b, 16).clone()
        base[0, :, 0, :] = v
        salience = torch.zeros(t, b, 16)
        salience[0, :, 0] = 0.8
        stamp = torch.zeros(t, b, 16, dtype=torch.int64)
        stamp[0, :, 0] = 1
        bank = make_bank(base, salience, stamp, now)
        bank.slots.requires_grad_(True)
        address = one_hot(torch.zeros(t, b, dtype=torch.int64))
        f = make_features(t, b, address=address, value=torch.randn(t, b, 16))
        out = self.sleep(f, {}, bank)
        expected = 0.25 * v
        torch.testing.assert_close(out.value[1, 0], expected[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(out.value[200, 1], expected[1], atol=1e-6, rtol=1e-6)
        self.assertEqual(out.stats["replays"].item(), 2.0)
        out.value[200, 0].sum().backward()
        self.assertIsNotNone(bank.slots.grad)
        self.assertTrue(torch.isfinite(bank.slots.grad).all())
        torch.testing.assert_close(
            bank.slots.grad[0, 0, 0, 8:24], torch.full((16,), 0.25), atol=1e-5, rtol=1e-5
        )
        self.assertEqual(set(out.tail), {"importance", "slow"})
        self.assertEqual(tuple(out.tail["importance"].shape), (b, 16))
        self.assertEqual(tuple(out.tail["slow"].shape), (b, 16, 16))
        for tensor in out.tail.values():
            self.assertFalse(tensor.requires_grad)
            self.assertTrue(tensor.is_contiguous())
            self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * tensor.element_size())
        self.assertEqual(set(out.stats), {"replays", "slow_change", "protected_mass"})
        for stat in out.stats.values():
            self.assertEqual(stat.dim(), 0)
            self.assertFalse(stat.requires_grad)
            self.assertTrue(torch.isfinite(stat))
        detached = Bank(bank.slots.detach().clone(), bank.stamp, bank.now)
        whole = self.sleep(f, {}, detached)
        pieces = []
        state = {}
        start = 0
        for stop in (128, 129, 260):
            part = self.sleep(slice_features(f, start, stop), state, slice_bank(detached, start, stop))
            pieces.append(part.value)
            state = part.tail
            start = stop
        torch.testing.assert_close(torch.cat(pieces, 0), whole.value, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(state["slow"], whole.tail["slow"], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
