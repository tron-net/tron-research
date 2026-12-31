import math
import unittest

import torch

from tron3.interfaces import Bank, Features, Read
from tron3.model import Settings
from tron3.modulation import Modulation


def make_features(t, b, seed=0, reward=True):
    g = torch.Generator().manual_seed(seed)
    lag = torch.randn(t, b, 8, generator=g)
    lag = lag / lag.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    key = torch.randn(t, b, 8, generator=g)
    key = key / key.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    value = torch.tanh(torch.randn(t, b, 16, generator=g))
    error = torch.tanh(torch.randn(t, b, 16, generator=g))
    r = torch.tanh(torch.randn(t, b, generator=g)) if reward else None
    address = torch.zeros(t, b, 16)
    write = torch.zeros(t, b, 16)
    rate = torch.rand(t, b, 1, generator=g)
    salience = torch.rand(t, b, 1, generator=g)
    return Features(address, write, key, lag, value, error, rate, salience, r)


def zeros_features(t, b, reward=True):
    zero16 = torch.zeros(t, b, 16)
    zero8 = torch.zeros(t, b, 8)
    zero1 = torch.zeros(t, b, 1)
    r = torch.zeros(t, b) if reward else None
    return Features(zero16, zero16, zero8, zero8, zero16, zero16.clone(), zero1, zero1.clone(), r)


def slice_features(f, lo, hi, lane=None):
    def take(x):
        if x is None:
            return None
        y = x[lo:hi]
        return y if lane is None else y[:, lane:lane + 1]

    return Features(*(take(x) for x in f))


def reference(f, state=None):
    value = f.value.float()
    t, b, d = value.shape
    state = {} if state is None else state
    e = state.get("eligibility")
    e = value.new_zeros(b, d) if e is None else e.float().clone()
    p = state.get("plastic")
    p = value.new_zeros(b, d) if p is None else p.float().clone()
    lag = f.lag.float().repeat(1, 1, 2)
    key = f.key.float().repeat(1, 1, 2)
    if f.reward is not None:
        m = torch.tanh(f.reward[..., None].float())
    else:
        m = torch.tanh(f.error.float())
    outs = []
    trace_abs = value.new_zeros(())
    modulation_abs = value.new_zeros(())
    plastic_change = value.new_zeros(())
    for i in range(t):
        outs.append(key[i] * p)
        u = lag[i] * value[i]
        prior_e = e
        e = 0.9 * e + 0.1 * u
        new_p = 0.995 * p + 0.005 * m[i] * prior_e
        trace_abs = trace_abs + e.abs().sum()
        modulation_abs = modulation_abs + m[i].abs().sum()
        plastic_change = plastic_change + (new_p - p).abs().sum()
        p = new_p
    out = torch.stack(outs) if t else value.new_empty((0, b, d))
    tail = {"eligibility": e.detach().clone(), "plastic": p.detach().clone()}
    stats = {
        "trace_abs": trace_abs,
        "modulation_abs": modulation_abs,
        "plastic_change": plastic_change,
    }
    return out, tail, stats


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.mod = Modulation(Settings(width=32, vocab=32, layers=2))

    def test_matches_explicit_loop_with_state_and_both_feedback_modes(self):
        f = make_features(9, 3, seed=3, reward=True)
        g = torch.Generator().manual_seed(4)
        state = {
            "eligibility": torch.randn(3, 16, generator=g) * 0.2,
            "plastic": torch.randn(3, 16, generator=g) * 0.2,
        }
        for features in (f, f._replace(reward=None)):
            got = self.mod(features, state)
            out, tail, stats = reference(features, state)
            self.assertIsInstance(got, Read)
            torch.testing.assert_close(got.value, out)
            self.assertEqual(set(got.tail), {"eligibility", "plastic"})
            for name in tail:
                torch.testing.assert_close(got.tail[name], tail[name])
            self.assertEqual(set(got.stats), {"trace_abs", "modulation_abs", "plastic_change"})
            for name in stats:
                self.assertEqual(got.stats[name].ndim, 0)
                torch.testing.assert_close(got.stats[name], stats[name])
            self.assertIsNone(got.bank)

    def test_geometric_decay_after_single_cue(self):
        t, b = 8, 2
        f = zeros_features(t, b, reward=True)
        lag = torch.zeros(t, b, 8)
        key = torch.zeros(t, b, 8)
        value = torch.zeros(t, b, 16)
        lag[0, :, 2] = 1.0
        value[0, :, 2] = 0.6
        value[0, :, 10] = -0.25
        key[:, :, 2] = 1.0
        f = f._replace(lag=lag, value=value, key=key, reward=torch.zeros(t, b))
        got = self.mod(f, {})
        factor = 0.1 * 0.9 ** (t - 1)
        expected = torch.zeros(b, 16)
        expected[:, 2] = 0.6 * factor
        expected[:, 10] = -0.25 * factor
        torch.testing.assert_close(got.tail["eligibility"], expected)
        expected_trace_abs = b * 0.1 * (0.6 + 0.25) * (1 - 0.9 ** t) / (1 - 0.9)
        torch.testing.assert_close(
            got.stats["trace_abs"], torch.tensor(expected_trace_abs)
        )
        torch.testing.assert_close(got.stats["modulation_abs"], torch.zeros(()))
        torch.testing.assert_close(got.tail["plastic"], torch.zeros(b, 16))
        torch.testing.assert_close(got.value, torch.zeros(t, b, 16))

    def test_zero_feedback_suppresses_writes_and_omitted_reward_uses_error(self):
        t, b = 4, 2
        f = zeros_features(t, b, reward=False)
        lag = torch.zeros(t, b, 8)
        key = torch.ones(t, b, 8)
        value = torch.zeros(t, b, 16)
        lag[0, :, 0] = 1.0
        value[0, :, 0] = 1.0
        error = torch.full((t, b, 16), 0.8)
        zero_reward = torch.zeros(t, b)
        zero_f = f._replace(
            lag=lag, value=value, key=key, error=error, reward=zero_reward
        )
        suppressed = self.mod(zero_f, {})
        torch.testing.assert_close(suppressed.tail["plastic"], torch.zeros(b, 16))
        torch.testing.assert_close(suppressed.value, torch.zeros(t, b, 16))
        torch.testing.assert_close(suppressed.stats["modulation_abs"], torch.zeros(()))
        torch.testing.assert_close(suppressed.stats["plastic_change"], torch.zeros(()))
        self.assertGreater(suppressed.stats["trace_abs"].item(), 0)

        omitted = self.mod(zero_f._replace(reward=None), {})
        expected = 0.005 * math.tanh(0.8) * 0.1
        torch.testing.assert_close(
            omitted.value[2, :, 0], torch.full((b,), expected)
        )
        self.assertEqual(omitted.value[2, :, 1:].abs().sum().item(), 0)
        self.assertGreater(omitted.tail["plastic"].abs().sum().item(), 0)

    def test_delayed_reward_inverts_next_read_and_has_no_same_tick_change(self):
        t, b = 4, 2
        f = zeros_features(t, b, reward=False)
        lag = torch.zeros(t, b, 8)
        key = torch.zeros(t, b, 8)
        value = torch.zeros(t, b, 16)
        lag[0, :, 1] = 1.0
        value[0, :, 1] = 0.8
        key[:, :, 1] = 1.0
        positive_reward = torch.zeros(t, b)
        negative_reward = torch.zeros(t, b)
        positive_reward[1] = 1.0
        negative_reward[1] = -1.0
        base = f._replace(lag=lag, value=value, key=key, reward=positive_reward)
        pos = self.mod(base, {})
        neg = self.mod(base._replace(reward=negative_reward), {})
        expected = 0.005 * math.tanh(1.0) * (0.1 * 0.8)
        torch.testing.assert_close(pos.value[2, :, 1], torch.full((b,), expected))
        torch.testing.assert_close(neg.value[2, :, 1], torch.full((b,), -expected))
        self.assertTrue((pos.value[2, :, 1] > 0).all())
        self.assertTrue((neg.value[2, :, 1] < 0).all())
        self.assertEqual(pos.value[:2].abs().sum().item(), 0)
        self.assertEqual(neg.value[:2].abs().sum().item(), 0)
        torch.testing.assert_close(pos.value[1], neg.value[1])

        changed_reward = positive_reward.clone()
        changed_reward[2] = 0.5
        later = self.mod(base._replace(reward=changed_reward), {})
        torch.testing.assert_close(later.value[:3], pos.value[:3])

        random_f = make_features(6, 2, seed=9, reward=True)
        mutated_lag = random_f.lag.clone()
        mutated_value = random_f.value.clone()
        mutated_lag[-1] += 0.5
        mutated_value[-1] = -mutated_value[-1]
        a = self.mod(random_f, {})
        b_out = self.mod(random_f._replace(lag=mutated_lag, value=mutated_value), {})
        torch.testing.assert_close(a.value, b_out.value)

    def test_reversal_changes_sign(self):
        t, b = 16, 2
        f = zeros_features(t, b, reward=False)
        lag = torch.ones(t, b, 8)
        key = torch.zeros(t, b, 8)
        key[:, :, 0] = 1.0
        value = torch.zeros(t, b, 16)
        value[:, :, 0] = 1.0
        reward = torch.ones(t, b)
        reward[4:] = -1.0
        got = self.mod(
            f._replace(lag=lag, value=value, key=key, reward=reward), {}
        )
        reading = got.value[:, :, 0]
        self.assertTrue((reading[2] > 0).all())
        self.assertTrue((reading[-1] < 0).all())
        self.assertTrue((reading > 0).any() and (reading < 0).any())

    def test_training_backward_is_finite_and_inference_adapts_without_mutation(self):
        t, b = 6, 2
        base = make_features(t, b, seed=5, reward=True)
        for use_reward in (True, False):
            tensors = []
            for name, x in zip(Features._fields, base):
                if x is None:
                    tensors.append(None)
                elif name in ("lag", "value", "key", "reward"):
                    tensors.append(x.clone().requires_grad_(True))
                elif name == "error" and not use_reward:
                    tensors.append(x.clone().requires_grad_(True))
                else:
                    tensors.append(x.clone())
            features = Features(*tensors)
            if not use_reward:
                features = features._replace(reward=None)
            e0 = torch.zeros(b, 16, requires_grad=True)
            p0 = torch.zeros(b, 16, requires_grad=True)
            read = self.mod(features, {"eligibility": e0, "plastic": p0})
            for name in read.stats:
                self.assertFalse(read.stats[name].requires_grad)
            for name in read.tail:
                self.assertFalse(read.tail[name].requires_grad)
            loss = read.value.square().mean() + 0.1 * read.value.abs().sum()
            loss.backward()
            grad_name = "reward" if use_reward else "error"
            for name in ("lag", "value", "key", grad_name):
                grad = getattr(features, name).grad
                self.assertIsNotNone(grad, name)
                self.assertTrue(torch.isfinite(grad).all(), name)
                self.assertGreater(grad.abs().sum().item(), 0, name)
            for grad in (e0.grad, p0.grad):
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())

        f = make_features(t, b, seed=7, reward=True)
        g = torch.Generator().manual_seed(8)
        state = {
            "eligibility": torch.randn(b, 16, generator=g),
            "plastic": torch.randn(b, 16, generator=g),
        }
        f_saved = [x.clone() if x is not None else None for x in f]
        s_saved = {k: v.clone() for k, v in state.items()}
        self.assertEqual(len(list(self.mod.parameters())), 0)
        self.mod.eval()
        with torch.inference_mode():
            got = self.mod(f, state)
        with torch.no_grad():
            expected = self.mod(f, state)
        for name, before in zip(Features._fields, f_saved):
            if before is not None:
                self.assertTrue(torch.equal(before, getattr(f, name)))
        for name, before in s_saved.items():
            self.assertTrue(torch.equal(before, state[name]))
        self.assertEqual(set(state), {"eligibility", "plastic"})
        for key, value in got.tail.items():
            self.assertFalse(value.requires_grad)
            self.assertTrue(torch.equal(value, expected.tail[key]))
        self.assertFalse(got.value.requires_grad)
        self.assertTrue(torch.equal(got.value, expected.value))
        self.assertGreater(got.tail["plastic"].abs().sum().item(), 0)

    def test_whole_equals_uneven_splits_prefix_causality_and_lane_independence(self):
        t, b = 17, 3
        f = make_features(t, b, seed=13, reward=True)
        g = torch.Generator().manual_seed(14)
        state = {
            "eligibility": torch.randn(b, 16, generator=g) * 0.1,
            "plastic": torch.randn(b, 16, generator=g) * 0.1,
        }
        whole = self.mod(f, state)
        cuts = [0, 3, 4, 9, 11, 17]
        carry = {k: v.clone() for k, v in state.items()}
        values = []
        sums = {"trace_abs": torch.zeros(()), "modulation_abs": torch.zeros(()),
                "plastic_change": torch.zeros(())}
        for lo, hi in zip(cuts, cuts[1:]):
            part = self.mod(slice_features(f, lo, hi), carry)
            values.append(part.value)
            carry = part.tail
            for name in sums:
                sums[name] = sums[name] + part.stats[name]
        torch.testing.assert_close(torch.cat(values), whole.value)
        for name in ("eligibility", "plastic"):
            torch.testing.assert_close(carry[name], whole.tail[name])
        for name in sums:
            torch.testing.assert_close(sums[name], whole.stats[name])

        prefix_len = 5
        prefix = self.mod(slice_features(f, 0, prefix_len), state)
        torch.testing.assert_close(prefix.value, whole.value[:prefix_len])
        mutated = []
        for name, x in zip(Features._fields, f):
            if x is None:
                mutated.append(None)
            elif name in ("address", "write", "rate", "salience"):
                mutated.append(x.clone())
            else:
                y = x.clone()
                y[prefix_len:] = -2.0 * y[prefix_len:] + 0.3
                mutated.append(y)
        changed = self.mod(Features(*mutated), state)
        torch.testing.assert_close(changed.value[:prefix_len], whole.value[:prefix_len])
        self.assertGreater((changed.value[prefix_len:] - whole.value[prefix_len:]).abs().max().item(), 0)

        lane_sums = {"trace_abs": torch.zeros(()), "modulation_abs": torch.zeros(()),
                     "plastic_change": torch.zeros(())}
        for lane in range(b):
            one = self.mod(
                slice_features(f, 0, t, lane),
                {k: v[lane:lane + 1] for k, v in state.items()},
            )
            torch.testing.assert_close(one.value, whole.value[:, lane:lane + 1])
            for name in ("eligibility", "plastic"):
                torch.testing.assert_close(one.tail[name], whole.tail[name][lane:lane + 1])
            for name in lane_sums:
                lane_sums[name] = lane_sums[name] + one.stats[name]
        for name in lane_sums:
            torch.testing.assert_close(lane_sums[name], whole.stats[name])

        changed_lane = []
        for name, x in zip(Features._fields, f):
            if x is None:
                changed_lane.append(None)
            elif name in ("lag", "value", "key", "error", "reward"):
                y = x.clone()
                y[:, 0] = 3.0 * y[:, 0] + 0.5
                changed_lane.append(y)
            else:
                changed_lane.append(x.clone())
        alt = self.mod(Features(*changed_lane), state)
        torch.testing.assert_close(alt.value[:, 1:], whole.value[:, 1:])
        for name in ("eligibility", "plastic"):
            torch.testing.assert_close(alt.tail[name][1:], whole.tail[name][1:])
        self.assertGreater((alt.value[:, 0] - whole.value[:, 0]).abs().max().item(), 0)

    def test_cpu_bf16_inputs_cast_to_fp32(self):
        t, b = 5, 2
        base = make_features(t, b, seed=31, reward=True)
        g = torch.Generator().manual_seed(32)
        state_f32 = {
            "eligibility": (torch.randn(b, 16, generator=g) * 0.1).to(torch.bfloat16).float(),
            "plastic": (torch.randn(b, 16, generator=g) * 0.1).to(torch.bfloat16).float(),
        }
        for use_reward in (True, False):
            f_bf16 = Features(
                *((x.to(torch.bfloat16) if x is not None else None) for x in base)
            )
            if not use_reward:
                f_bf16 = f_bf16._replace(reward=None)
            f_fp32 = Features(
                *((x.float() if x is not None else None) for x in f_bf16)
            )
            s_bf16 = {k: v.to(torch.bfloat16) for k, v in state_f32.items()}
            got = self.mod(f_bf16, s_bf16)
            expected = self.mod(f_fp32, state_f32)
            self.assertEqual(got.value.dtype, torch.float32)
            torch.testing.assert_close(got.value, expected.value)
            for name in ("eligibility", "plastic"):
                self.assertEqual(got.tail[name].dtype, torch.float32)
                torch.testing.assert_close(got.tail[name], expected.tail[name])
            for name in got.stats:
                self.assertEqual(got.stats[name].dtype, torch.float32)
                torch.testing.assert_close(got.stats[name], expected.stats[name])

    def test_bounded_detached_storage_and_bank_unused(self):
        t, b = 256, 2
        g = torch.Generator().manual_seed(41)
        lag = torch.randn(t, b, 8, generator=g)
        lag = lag / lag.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        key = torch.randn(t, b, 8, generator=g)
        key = key / key.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        value = torch.tanh(torch.randn(t, b, 16, generator=g))
        error = torch.tanh(torch.randn(t, b, 16, generator=g))
        reward = 3.0 * torch.tanh(torch.randn(t, b, generator=g))
        f = Features(
            torch.zeros(t, b, 16), torch.zeros(t, b, 16), key, lag, value, error,
            torch.rand(t, b, 1, generator=g), torch.rand(t, b, 1, generator=g), reward,
        )
        bank = Bank(
            torch.randn(t, b, 16, 41, generator=g),
            torch.ones(t, b, 16, dtype=torch.int64),
            torch.ones(t, b, 1, dtype=torch.int64),
        )
        bank_saved = tuple(x.clone() for x in bank)
        got = self.mod(f, {}, bank)
        self.assertIsNone(got.bank)
        self.assertTrue(torch.isfinite(got.value).all())
        self.assertLessEqual(got.tail["plastic"].abs().max().item(), 1.0 + 1e-3)
        self.assertLessEqual(got.tail["eligibility"].abs().max().item(), 1.0 + 1e-3)
        self.assertLessEqual(got.value.abs().max().item(), 1.0 + 1e-3)
        self.assertEqual(set(got.tail), {"eligibility", "plastic"})
        self.assertEqual(set(got.stats), {"trace_abs", "modulation_abs", "plastic_change"})
        for name, tensor in got.tail.items():
            self.assertEqual(tuple(tensor.shape), (b, 16), name)
            self.assertEqual(tensor.dtype, torch.float32, name)
            self.assertTrue(tensor.is_contiguous(), name)
            self.assertFalse(tensor.requires_grad, name)
            self.assertIsNone(tensor.grad_fn, name)
            self.assertEqual(
                tensor.untyped_storage().nbytes(),
                tensor.numel() * tensor.element_size(),
                name,
            )
        self.assertNotEqual(
            got.tail["eligibility"].data_ptr(), got.tail["plastic"].data_ptr()
        )
        for tensor in got.stats.values():
            self.assertEqual(tensor.ndim, 0)
            self.assertEqual(tensor.device, f.value.device)
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertFalse(tensor.requires_grad)
            self.assertTrue(torch.isfinite(tensor).all())
        for before, after in zip(bank_saved, bank):
            self.assertTrue(torch.equal(before, after))
        f_saved = [x.clone() if x is not None else None for x in f]
        for before, after in zip(f_saved, f):
            if before is not None:
                self.assertTrue(torch.equal(before, after))


if __name__ == "__main__":
    unittest.main()
