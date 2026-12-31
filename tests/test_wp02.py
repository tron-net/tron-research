import unittest

import torch

from tron3.episodes import Episodes
from tron3.interfaces import Features
from tron3.model import Settings


def make_features(t, b, *, write=None, key=None, lag=None, value=None,
                  salience=None, dtype=torch.float32):
    def field(x, shape, default=0.0):
        if x is None:
            x = torch.full(shape, default, dtype=torch.float32)
        else:
            x = torch.as_tensor(x, dtype=torch.float32).clone()
            if x.shape != shape:
                x = x.expand(shape).clone()
        return x.to(dtype)

    return Features(
        address=field(None, (t, b, 16)),
        write=field(write, (t, b, 16)),
        key=field(key, (t, b, 8)),
        lag=field(lag, (t, b, 8)),
        value=field(value, (t, b, 16)),
        error=field(None, (t, b, 16)),
        rate=field(None, (t, b, 1)),
        salience=field(salience, (t, b, 1), 0.1),
        reward=None,
    )


def write_slots(indices):
    idx = torch.as_tensor(indices, dtype=torch.long)
    out = torch.zeros(*idx.shape, 16)
    return out.scatter(-1, idx.unsqueeze(-1), 1.0)


def select_features(f, fn):
    return Features(*(None if x is None else fn(x) for x in f))


def chunk_features(f, splits):
    chunks = []
    start = 0
    for size in splits:
        end = start + size
        chunks.append(select_features(f, lambda x, a=start, e=end: x[a:e]))
        start = end
    return chunks


def unit(index, size=8):
    x = torch.zeros(size)
    x[index] = 1.0
    return x


class TestWP02(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.cfg = Settings(width=32, vocab=32, layers=2)
        self.m = Episodes(self.cfg)

    def test_constructor(self):
        self.assertIsInstance(self.m.link_scale, float)
        self.assertEqual(self.m.link_scale, 0.25)
        self.assertEqual(list(self.m.parameters()), [])

    def test_accept_reject_missing_lag(self):
        t, b = 2, 1
        value = torch.stack((torch.linspace(-0.5, 0.5, 16),
                             torch.linspace(0.2, 0.8, 16)), 0)[:, None, :]
        # Row zero has the initial, missing lag; row one is rejected.
        lag = torch.zeros(t, b, 8)
        lag[1, 0] = unit(1)
        write = write_slots([[3], [5]])
        salience = torch.tensor([[[0.9]], [[0.1]]])
        f = make_features(t, b, write=write, lag=lag, value=value,
                          salience=salience, key=torch.ones(t, b, 8) * 0.1)
        out = self.m(f, {})

        self.assertEqual(out.value.shape, (t, b, 16))
        self.assertEqual(out.value.dtype, torch.float32)
        self.assertEqual(out.bank.slots.shape, (t, b, 16, 41))
        self.assertEqual(out.bank.stamp.shape, (t, b, 16))
        self.assertEqual(out.bank.now.shape, (t, b, 1))
        self.assertEqual(out.bank.stamp.dtype, torch.int64)
        self.assertEqual(out.bank.now.dtype, torch.int64)

        record = torch.cat((torch.zeros(8), value[0, 0],
                            torch.zeros(16), torch.tensor([0.9])))
        # Prior snapshots: empty at tick zero, recorded after acceptance.
        self.assertEqual(out.bank.slots[0].abs().sum(), 0)
        self.assertTrue(torch.equal(out.bank.slots[1, 0, 3], record))
        # Missing lag is stored as zero key fields and never corrupts values.
        self.assertEqual(out.bank.slots[1, 0, 3, :8].abs().sum(), 0)
        # Rejection at tick one leaves the final state unchanged.
        self.assertEqual(out.tail["last"].shape, (b, 16))
        self.assertEqual(out.tail["slots"].shape, (b, 16, 41))
        self.assertEqual(out.tail["stamp"].shape, (b, 16))
        self.assertEqual(out.tail["clock"].shape, (b, 1))
        self.assertTrue(torch.equal(out.tail["last"][0], value[0, 0]))
        self.assertTrue(torch.equal(out.tail["slots"][0, 3], record))
        self.assertEqual(out.tail["slots"][0, 5].abs().sum(), 0)
        self.assertEqual(out.tail["stamp"][0, 3].item(), 1)
        self.assertEqual(out.tail["stamp"][0, 5].item(), 0)
        self.assertTrue(torch.equal(out.tail["clock"],
                                    torch.tensor([[2]], dtype=torch.int64)))
        # Read before write gives zero on tick zero and v0 on tick one.
        self.assertEqual(out.value[0].abs().sum(), 0)
        torch.testing.assert_close(out.value[1, 0], value[0, 0])
        self.assertEqual(out.stats["admissions"].item(), 1.0)
        self.assertEqual(out.stats["collisions"].item(), 0.0)
        self.assertEqual(out.stats["occupied"].item(), 1.0)
        for stat in out.stats.values():
            self.assertEqual(stat.ndim, 0)
            self.assertFalse(stat.requires_grad)
            self.assertEqual(stat.device, f.value.device)

    def test_eviction_preserves_predecessor(self):
        t, b = 4, 1
        lags = torch.stack((unit(0), unit(1), unit(2), unit(3)))[:, None, :]
        vals = torch.stack(tuple(torch.full((16,), 0.25 * (i + 1))
                                 for i in range(4)))[:, None, :]
        write = write_slots([[2], [0], [2], [0]])
        salience = torch.tensor([[[0.9]], [[0.1]], [[0.8]], [[0.1]]])
        f = make_features(t, b, write=write, lag=lags, value=vals,
                          salience=salience)
        out = self.m(f, {})
        r0 = torch.cat((lags[0, 0], vals[0, 0], torch.zeros(16),
                        torch.tensor([0.9])))
        r2 = torch.cat((lags[2, 0], vals[2, 0], vals[0, 0],
                        torch.tensor([0.8])))
        # The evicted record survives in the prior snapshot at tick two.
        self.assertTrue(torch.equal(out.bank.slots[2, 0, 2], r0))
        self.assertTrue(torch.equal(out.tail["slots"][0, 2], r2))
        # Link slot stores the preceding admitted value.
        torch.testing.assert_close(out.tail["slots"][0, 2, 24:40], vals[0, 0])
        self.assertEqual(out.tail["stamp"][0, 2].item(), 3)
        self.assertTrue(torch.equal(out.tail["stamp"][0, [0, 1] + list(range(3, 16))],
                                    torch.zeros(15, dtype=torch.int64)))
        # Reads at ticks one and two see the old record; tick three sees new.
        torch.testing.assert_close(out.value[1, 0], vals[0, 0])
        torch.testing.assert_close(out.value[2, 0], vals[0, 0])
        torch.testing.assert_close(out.value[3, 0], vals[2, 0] + 0.25 * vals[0, 0])
        self.assertEqual(out.stats["admissions"].item(), 2.0)
        self.assertEqual(out.stats["collisions"].item(), 1.0)
        self.assertEqual(out.stats["occupied"].item(), 3.0)

    def test_timestamps_past_2_24(self):
        base = 2 ** 24 + 7
        t, b = 4, 1
        e0 = unit(0)
        lags = e0.expand(t, b, 8)
        vals = torch.stack(tuple(torch.full((16,), 0.1 * (i + 1))
                                 for i in range(t)))[:, None, :]
        write = write_slots([[0], [1], [2], [0]])
        salience = torch.tensor([[[0.9]], [[0.9]], [[0.1]], [[0.1]]])
        keys = torch.zeros(t, b, 8)
        keys[2:, 0] = e0
        f = make_features(t, b, write=write, key=keys, lag=lags, value=vals,
                          salience=salience)
        state = {
            "last": torch.zeros(b, 16),
            "slots": torch.zeros(b, 16, 41),
            "stamp": torch.zeros(b, 16, dtype=torch.int64),
            "clock": torch.tensor([[base]], dtype=torch.int64),
        }
        out = self.m(f, state)
        self.assertEqual(out.tail["clock"].dtype, torch.int64)
        self.assertTrue(torch.equal(out.tail["clock"],
                                    torch.tensor([[base + t]], dtype=torch.int64)))
        self.assertTrue(torch.equal(
            out.bank.now[:, 0, 0],
            torch.tensor([base + i for i in range(1, t + 1)], dtype=torch.int64)))
        self.assertEqual(out.tail["stamp"][0, 0].item(), base + 1)
        self.assertEqual(out.tail["stamp"][0, 1].item(), base + 2)
        self.assertEqual(out.tail["stamp"][0, 2].item(), 0)
        self.assertGreater(int(out.tail["stamp"][0, 1]), 2 ** 24)
        # Exact int64 age makes slot one newer despite equal similarity.
        torch.testing.assert_close(out.value[2, 0],
                                   vals[1, 0] + 0.25 * vals[0, 0])

    def test_similarity_vs_age(self):
        m = Episodes(self.cfg)
        m.link_scale = 0.0
        t, b = 4, 1
        e0, e1 = unit(0), unit(1)
        lags = torch.zeros(t, b, 8)
        lags[0, 0], lags[1, 0] = e0, e1
        keys = torch.zeros(t, b, 8)
        keys[2, 0], keys[3, 0] = e0, e1
        vals = torch.stack(tuple(torch.full((16,), 0.1 * (i + 1))
                                 for i in range(t)))[:, None, :]
        write = write_slots([[0], [1], [0], [0]])
        salience = torch.tensor([[[0.9]], [[0.9]], [[0.1]], [[0.1]]])
        f = make_features(t, b, write=write, key=keys, lag=lags, value=vals,
                          salience=salience)
        out = m(f, {})
        # Similarity beats the small age penalty for the older matching slot.
        torch.testing.assert_close(out.value[2, 0], vals[0, 0])
        torch.testing.assert_close(out.value[3, 0], vals[1, 0])

        # With equal stored keys and equal similarity, the newer slot wins.
        m2 = Episodes(self.cfg)
        m2.link_scale = 0.0
        t2 = 3
        lags2 = e0.expand(t2, b, 8).clone()
        keys2 = torch.zeros(t2, b, 8)
        keys2[2, 0] = e0
        vals2 = torch.stack(tuple(torch.full((16,), 0.2 * (i + 1))
                                  for i in range(t2)))[:, None, :]
        write2 = write_slots([[0], [1], [0]])
        salience2 = torch.tensor([[[0.9]], [[0.9]], [[0.1]]])
        f2 = make_features(t2, b, write=write2, key=keys2, lag=lags2,
                           value=vals2, salience=salience2)
        out2 = m2(f2, {})
        torch.testing.assert_close(out2.value[2, 0], vals2[1, 0])

    def test_blank_reads(self):
        t, b = 2, 2
        write = write_slots([[0, 1], [2, 3]])
        f = make_features(t, b, write=write,
                          salience=torch.full((t, b, 1), 0.1),
                          key=torch.randn(t, b, 8),
                          lag=torch.randn(t, b, 8),
                          value=torch.randn(t, b, 16))
        out = self.m(f, {})
        self.assertEqual(out.value.shape, (t, b, 16))
        self.assertTrue(torch.equal(out.value, torch.zeros(t, b, 16)))
        self.assertTrue(torch.equal(out.bank.slots, torch.zeros(t, b, 16, 41)))
        self.assertTrue(torch.equal(out.bank.stamp, torch.zeros(t, b, 16,
                                                               dtype=torch.int64)))
        self.assertTrue(torch.equal(out.bank.now,
                                    torch.tensor([1, 2]).view(t, 1, 1).expand(t, b, 1)))
        for name in ("last", "slots"):
            self.assertTrue(torch.equal(out.tail[name],
                                        torch.zeros_like(out.tail[name])))
        self.assertTrue(torch.equal(out.tail["stamp"],
                                    torch.zeros(b, 16, dtype=torch.int64)))
        self.assertTrue(torch.equal(out.tail["clock"],
                                    torch.full((b, 1), 2, dtype=torch.int64)))
        for stat in out.stats.values():
            self.assertEqual(stat.item(), 0.0)

    def test_link_scale_zero(self):
        t, b = 3, 1
        lags = torch.zeros(t, b, 8)
        lags[0, 0], lags[1, 0] = unit(0), unit(1)
        keys = torch.zeros(t, b, 8)
        keys[2, 0] = unit(1)
        vals = torch.stack(tuple(torch.full((16,), 0.3 * (i + 1))
                                 for i in range(t)))[:, None, :]
        write = write_slots([[0], [1], [0]])
        salience = torch.tensor([[[0.9]], [[0.9]], [[0.1]]])
        f = make_features(t, b, write=write, key=keys, lag=lags, value=vals,
                          salience=salience)
        out = self.m(f, {})
        torch.testing.assert_close(out.value[2, 0],
                                   vals[1, 0] + 0.25 * vals[0, 0])
        self.m.link_scale = 0.0
        out0 = self.m(f, {})
        torch.testing.assert_close(out0.value[2, 0], vals[1, 0])
        self.assertGreater((out.value - out0.value).abs().max(), 0)

    def test_sleep_only_bank_equivalence(self):
        t, b = 5, 2
        write = write_slots(torch.randint(16, (t, b)))
        f = make_features(
            t, b, write=write,
            key=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            lag=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            value=torch.randn(t, b, 16).tanh(),
            salience=torch.rand(t, b, 1),
        )
        full = Episodes(self.cfg)(f, {})
        sleep_cfg = Settings(width=32, vocab=32, layers=2,
                             episodes=False, sleep=True)
        sleep = Episodes(sleep_cfg)(f, {})
        none_cfg = Settings(width=32, vocab=32, layers=2,
                            episodes=False, sleep=False)
        none = Episodes(none_cfg)(f, {})
        for other in (sleep, none):
            self.assertIsNotNone(other.bank)
            self.assertEqual(other.bank.slots.shape, (t, b, 16, 41))
            torch.testing.assert_close(other.bank.slots, full.bank.slots,
                                       atol=0, rtol=0)
            self.assertTrue(torch.equal(other.bank.stamp, full.bank.stamp))
            self.assertTrue(torch.equal(other.bank.now, full.bank.now))
            for name in ("last", "slots", "stamp", "clock"):
                self.assertTrue(torch.equal(other.tail[name], full.tail[name]))
            for name in ("admissions", "collisions", "occupied"):
                self.assertTrue(torch.equal(other.stats[name], full.stats[name]))
            self.assertEqual(other.value.dtype, torch.float32)
            self.assertTrue(torch.equal(other.value, torch.zeros_like(other.value)))
        self.assertGreater(full.value.abs().sum(), 0)

    def test_salience_gradients(self):
        t, b = 2, 1
        p = torch.tensor([[[0.9]], [[0.1]]], requires_grad=True)
        v0 = torch.linspace(-0.4, 0.6, 16)
        vals = torch.stack((v0, torch.full((16,), 0.2)))[:, None, :]
        lags = torch.zeros(t, b, 8)
        lags[0, 0] = unit(0)
        keys = torch.zeros(t, b, 8)
        keys[1, 0] = unit(0)
        f = make_features(t, b, write=write_slots([[0], [0]]), key=keys,
                          lag=lags, value=vals, salience=p)
        out = self.m(f, {})
        out.value[1].sum().backward()
        self.assertIsNotNone(p.grad)
        self.assertTrue(torch.isfinite(p.grad).all())
        torch.testing.assert_close(p.grad[0, 0, 0], v0.sum())

        # A rejected tick still carries the straight-through gate gradient.
        p2 = torch.full((t, b, 1), 0.2, requires_grad=True)
        f2 = make_features(t, b, write=write_slots([[0], [0]]), key=keys,
                           lag=lags, value=vals, salience=p2)
        out2 = self.m(f2, {})
        out2.bank.slots.sum().backward()
        self.assertIsNotNone(p2.grad)
        self.assertTrue(torch.isfinite(p2.grad).all())
        self.assertGreater(p2.grad.abs().sum(), 0)

    def test_whole_vs_uneven_splits_with_state(self):
        t, b = 13, 2
        f = make_features(
            t, b,
            write=write_slots(torch.randint(16, (t, b))),
            key=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            lag=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            value=torch.randn(t, b, 16).tanh(),
            salience=torch.rand(t, b, 1),
        )
        full = Episodes(self.cfg)(f, {})
        chunks = chunk_features(f, [1, 4, 2, 3, 3])
        state = {}
        outs = []
        for chunk in chunks:
            out = Episodes(self.cfg)(chunk, state)
            outs.append(out)
            state = out.tail
        value = torch.cat([o.value for o in outs], 0)
        slots = torch.cat([o.bank.slots for o in outs], 0)
        stamp = torch.cat([o.bank.stamp for o in outs], 0)
        now = torch.cat([o.bank.now for o in outs], 0)
        torch.testing.assert_close(value, full.value, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(slots, full.bank.slots, atol=2e-5, rtol=2e-5)
        self.assertTrue(torch.equal(stamp, full.bank.stamp))
        self.assertTrue(torch.equal(now, full.bank.now))
        for name in ("last", "slots"):
            torch.testing.assert_close(state[name], full.tail[name],
                                       atol=2e-5, rtol=2e-5)
        for name in ("stamp", "clock"):
            self.assertTrue(torch.equal(state[name], full.tail[name]))
        for name in ("admissions", "collisions", "occupied"):
            total = sum((o.stats[name] for o in outs), torch.zeros(()))
            torch.testing.assert_close(total, full.stats[name])

        # An integrator limiting calls to 128 ticks keeps state and gradients.
        big_t = 132
        p = (torch.rand(big_t, 1, 1) > 0.3).float() * 0.6 + 0.2
        p.requires_grad_(True)
        big = make_features(
            big_t, 1,
            write=write_slots(torch.randint(16, (big_t, 1))),
            key=torch.nn.functional.normalize(torch.randn(big_t, 1, 8), dim=-1),
            lag=torch.nn.functional.normalize(torch.randn(big_t, 1, 8), dim=-1),
            value=torch.randn(big_t, 1, 16).tanh(),
            salience=(torch.rand(big_t, 1, 1) > 0.3).float() * 0.6 + 0.2,
        )
        big = Features(*(
            x if i != 7 else p for i, x in enumerate(big)
        ))
        big_full = Episodes(self.cfg)(big, {})
        first, second = chunk_features(big, [128, 4])
        o1 = Episodes(self.cfg)(first, {})
        o2 = Episodes(self.cfg)(second, o1.tail)
        big_value = torch.cat([o1.value, o2.value], 0)
        torch.testing.assert_close(big_value, big_full.value,
                                   atol=2e-5, rtol=2e-5)
        loss = o1.value.square().mean() + o2.value.square().mean()
        loss.backward()
        self.assertIsNotNone(p.grad)
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_prefix_causality(self):
        t, b = 6, 2
        f = make_features(
            t, b,
            write=write_slots(torch.randint(16, (t, b))),
            key=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            lag=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            value=torch.randn(t, b, 16).tanh(),
            salience=torch.rand(t, b, 1),
        )
        full = Episodes(self.cfg)(f, {})
        prefix = select_features(f, lambda x: x[:4])
        pre = Episodes(self.cfg)(prefix, {})
        torch.testing.assert_close(full.value[:4], pre.value)
        torch.testing.assert_close(full.bank.slots[:4], pre.bank.slots)
        self.assertTrue(torch.equal(full.bank.stamp[:4], pre.bank.stamp))
        self.assertTrue(torch.equal(full.bank.now[:4], pre.bank.now))
        alt_fields = []
        for x in f:
            if x is None:
                alt_fields.append(None)
                continue
            y = x.clone()
            y[4:] = -y[4:] if y.is_floating_point() else y[4:]
            alt_fields.append(y)
        alt = Features(*alt_fields)
        # Flip future writes and salience so the suffix definitely changes.
        alt_write = alt.write.clone()
        alt_write[4:] = write_slots(torch.randint(16, (2, b)))
        alt = alt._replace(write=alt_write,
                           salience=torch.cat((alt.salience[:4],
                                               torch.ones(2, b, 1)), 0))
        changed = Episodes(self.cfg)(alt, {})
        torch.testing.assert_close(changed.value[:4], full.value[:4])
        torch.testing.assert_close(changed.bank.slots[:4], full.bank.slots[:4])
        self.assertTrue(torch.equal(changed.bank.stamp[:4], full.bank.stamp[:4]))
        self.assertGreater((changed.value[4:] - full.value[4:]).abs().max(), 0)

    def test_independent_lanes(self):
        t, b = 6, 3
        f = make_features(
            t, b,
            write=write_slots(torch.randint(16, (t, b))),
            key=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            lag=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            value=torch.randn(t, b, 16).tanh(),
            salience=torch.rand(t, b, 1),
        )
        full = Episodes(self.cfg)(f, {})
        totals = {name: torch.zeros(()) for name in full.stats}
        for i in range(b):
            fi = select_features(f, lambda x, i=i: x[:, i:i + 1])
            out = Episodes(self.cfg)(fi, {})
            torch.testing.assert_close(out.value, full.value[:, i:i + 1],
                                       atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(out.bank.slots,
                                       full.bank.slots[:, i:i + 1],
                                       atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.equal(out.bank.stamp,
                                        full.bank.stamp[:, i:i + 1]))
            self.assertTrue(torch.equal(out.bank.now,
                                        full.bank.now[:, i:i + 1]))
            for name in ("last", "slots"):
                torch.testing.assert_close(out.tail[name],
                                           full.tail[name][i:i + 1],
                                           atol=1e-6, rtol=1e-6)
            for name in ("stamp", "clock"):
                self.assertTrue(torch.equal(out.tail[name],
                                            full.tail[name][i:i + 1]))
            for name in totals:
                totals[name] = totals[name] + out.stats[name]
        for name in totals:
            torch.testing.assert_close(totals[name], full.stats[name])

    def test_finite_backward_and_no_mutation(self):
        t, b = 4, 1
        e0, e1 = unit(0), unit(1)
        lags = torch.zeros(t, b, 8)
        lags[0, 0], lags[1, 0] = e0, e1
        keys = torch.zeros(t, b, 8)
        keys[2, 0] = (e0 + e1) / (2 ** 0.5)
        vals = torch.stack(tuple(torch.full((16,), 0.1 * (i + 1))
                                 for i in range(t)))[:, None, :]
        write = write_slots([[0], [1], [0], [0]])
        salience = torch.tensor([[[0.9]], [[0.9]], [[0.1]], [[0.1]]])
        f = make_features(t, b, write=write, key=keys, lag=lags, value=vals,
                          salience=salience)
        used = ("write", "key", "lag", "value", "salience")
        for name in used:
            getattr(f, name).requires_grad_(True)
        before = {name: getattr(f, name).detach().clone() for name in used}
        out = self.m(f, {})
        for name in used:
            self.assertTrue(torch.equal(getattr(f, name), before[name]))
        loss = out.value[2].square().mean() + out.bank.slots.square().mean()
        loss.backward()
        for name in used:
            grad = getattr(f, name).grad
            self.assertIsNotNone(grad, name)
            self.assertTrue(torch.isfinite(grad).all(), name)
            self.assertGreater(grad.abs().sum(), 0, name)
        for key in out.tail:
            self.assertFalse(out.tail[key].requires_grad)
            self.assertIsNone(out.tail[key].grad_fn)

    def test_cpu_bf16_inputs_cast_to_fp32(self):
        t, b = 4, 2
        f16 = make_features(
            t, b,
            write=write_slots(torch.randint(16, (t, b))),
            key=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            lag=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
            value=torch.randn(t, b, 16).tanh(),
            salience=torch.rand(t, b, 1),
            dtype=torch.bfloat16,
        )
        out = Episodes(self.cfg)(f16, {})
        f32 = select_features(f16, lambda x: x.float())
        ref = Episodes(self.cfg)(f32, {})
        self.assertEqual(out.value.dtype, torch.float32)
        self.assertEqual(out.bank.slots.dtype, torch.float32)
        self.assertEqual(out.bank.stamp.dtype, torch.int64)
        self.assertEqual(out.bank.now.dtype, torch.int64)
        self.assertEqual(out.tail["last"].dtype, torch.float32)
        self.assertEqual(out.tail["slots"].dtype, torch.float32)
        self.assertEqual(out.tail["stamp"].dtype, torch.int64)
        self.assertEqual(out.tail["clock"].dtype, torch.int64)
        for stat in out.stats.values():
            self.assertEqual(stat.dtype, torch.float32)
            self.assertTrue(torch.isfinite(stat))
        self.assertTrue(torch.isfinite(out.value).all())
        torch.testing.assert_close(out.value, ref.value, atol=0, rtol=0)
        self.assertEqual(f16.value.dtype, torch.bfloat16)

    def test_bounded_detached_storage(self):
        b = 2
        sizes = {}
        for t in (3, 9):
            idx = torch.randint(16, (t, b))
            f = make_features(
                t, b,
                write=write_slots(idx),
                key=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
                lag=torch.nn.functional.normalize(torch.randn(t, b, 8), dim=-1),
                value=torch.randn(t, b, 16).tanh(),
                salience=torch.full((t, b, 1), 0.9),
            )
            f.salience.requires_grad_(True)
            out = self.m(f, {})
            expected = {
                "last": (b, 16),
                "slots": (b, 16, 41),
                "stamp": (b, 16),
                "clock": (b, 1),
            }
            self.assertEqual(set(out.tail), set(expected))
            for name, shape in expected.items():
                x = out.tail[name]
                self.assertEqual(tuple(x.shape), shape)
                self.assertTrue(x.is_contiguous())
                self.assertFalse(x.requires_grad)
                self.assertIsNone(x.grad_fn)
                self.assertEqual(x.storage_offset(), 0)
                self.assertEqual(x.untyped_storage().nbytes(),
                                 x.numel() * x.element_size())
            sizes[t] = {name: out.tail[name].untyped_storage().nbytes()
                        for name in expected}
            state = out.tail
            state_before = {name: x.clone() for name, x in state.items()}
            nxt = select_features(f, lambda x: x[:2])
            nxt_out = self.m(nxt, state)
            for name in state:
                self.assertTrue(torch.equal(state[name], state_before[name]))
            for name in expected:
                self.assertEqual(nxt_out.tail[name].untyped_storage().nbytes(),
                                 out.tail[name].untyped_storage().nbytes())
        self.assertEqual(sizes[3], sizes[9])
