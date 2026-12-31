import contextlib
import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

import tron3.chat as chat
from mind.filters import Codec


class ToyCodec:
    def __init__(self, end=0):
        self.end = end
        self.decoded = []

    def decode(self, ids):
        ids = list(ids)
        self.decoded.append(ids)
        return ",".join(str(i) for i in ids)

    def prompt(self, text):
        return [ord(ch) % 7 + 1 for ch in "User: " + text + "\nTron:"]


class PickledPayload:
    pass


class ScriptedModel(nn.Module):
    """Deterministic next-token logits selected by processed token count."""

    def __init__(self, script=None, *, vocab=8, context=4, table=None):
        super().__init__()
        self.cfg = SimpleNamespace(context=context)
        self.embedding = nn.Embedding(vocab, 2)
        if table is None:
            if script is None:
                raise ValueError("script or table required")
            table = torch.zeros(len(script), vocab)
            for i, token in enumerate(script):
                table[i, token] = 10.0
        else:
            table = torch.as_tensor(table, dtype=torch.float32).clone()
        self.register_buffer("table", table)
        self.vocab = vocab
        self.calls = []
        self.inference = []

    def forward(self, ids, state=None):
        self.inference.append(torch.is_inference_mode_enabled())
        self.calls.append(ids.detach().cpu().clone())
        t, b = ids.shape
        if state is None:
            history = ids.new_empty((0, b))
            count = torch.zeros((), dtype=torch.long, device=ids.device)
        else:
            layers, memory = state
            history = layers[0][0]
            count = memory["count"]
        steps = torch.arange(t, dtype=torch.long, device=ids.device)
        index = (count + steps + 1).clamp(max=self.table.shape[0] - 1)
        logits = self.table[index].unsqueeze(1).expand(t, b, -1).contiguous()
        new_count = count + t
        new_history = torch.cat((history, ids), 0)
        new_layers = [
            (new_history.detach().clone(), new_count.view(1).detach().clone())
        ]
        new_memory = {
            "count": new_count.detach().clone(),
            "last": ids[-1].detach().clone(),
        }
        return logits, (new_layers, new_memory)


class RecurrentModel(nn.Module):
    """Small time-major recurrent language model with nested tensor state."""

    def __init__(self, vocab=11, width=6, context=3):
        super().__init__()
        self.cfg = SimpleNamespace(context=context)
        self.embedding = nn.Embedding(vocab, width)
        self.recur = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, width, bias=False)
        self.width = width

    def forward(self, ids, state=None):
        t, b = ids.shape
        if state is None:
            h = torch.zeros(b, self.width, dtype=self.embedding.weight.dtype)
            acc = torch.zeros_like(h)
            clock = torch.zeros((), dtype=torch.long)
        else:
            layers, memory = state
            h, acc = layers[0]
            clock = memory["clock"]
        rows = []
        for step in range(t):
            x = self.embedding(ids[step])
            h = torch.tanh(x + self.recur(h))
            acc = acc + 0.1 * h
            rows.append(torch.tanh(self.head(h)) @ self.embedding.weight.T)
        logits = torch.stack(rows, 0)
        tail = (
            [(h.detach().clone(), acc.detach().clone())],
            {"clock": (clock + t).detach().clone()},
        )
        return logits, tail


def assert_state_equal(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertIsInstance(right, torch.Tensor)
        test.assertEqual(left.dtype, right.dtype)
        test.assertEqual(tuple(left.shape), tuple(right.shape))
        test.assertTrue(torch.equal(left, right))
        return
    if type(left) is tuple:
        test.assertIsInstance(right, tuple)
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_state_equal(test, a, b)
        return
    if type(left) is list:
        test.assertIsInstance(right, list)
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_state_equal(test, a, b)
        return
    if type(left) is dict:
        test.assertIsInstance(right, dict)
        test.assertEqual(set(left), set(right))
        for key in left:
            assert_state_equal(test, left[key], right[key])
        return
    test.assertEqual(left, right)


class DummyBundleModel(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.weight = nn.Parameter(torch.zeros(1, 2))


class WP06Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_load_bundle_validation_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "model.pt"
            good = {
                "config": {"vocab": 7, "width": 6, "layers": 1},
                "weights": {"weight": torch.tensor([[1.0, 2.0]])},
                "codec": None,
            }
            torch.save(good, path)
            with mock.patch.object(
                chat, "Settings", side_effect=lambda **kwargs: kwargs
            ), mock.patch.object(chat, "Tron3", DummyBundleModel):
                model, codec = chat.load(path, "cpu")
                self.assertIsInstance(model, DummyBundleModel)
                self.assertEqual(
                    model.settings, {"vocab": 7, "width": 6, "layers": 1}
                )
                torch.testing.assert_close(
                    model.weight, torch.tensor([[1.0, 2.0]])
                )
                self.assertFalse(model.training)
                self.assertIsInstance(codec, Codec)
                self.assertIsNone(codec.spec)
                self.assertEqual(codec.end, 256)

                malformed = [
                    {"weights": good["weights"], "codec": None},
                    {"config": good["config"], "codec": None},
                    {"config": good["config"], "weights": good["weights"]},
                    {
                        "config": [7],
                        "weights": good["weights"],
                        "codec": None,
                    },
                    {
                        "config": good["config"],
                        "weights": [1],
                        "codec": None,
                    },
                    {
                        "config": good["config"],
                        "weights": good["weights"],
                        "codec": 5,
                    },
                    {
                        "config": good["config"],
                        "weights": {"bad": torch.tensor([1.0])},
                        "codec": None,
                    },
                    [good],
                    torch.tensor([1]),
                ]
                for index, bundle in enumerate(malformed):
                    bad_path = root / f"bad-{index}.pt"
                    torch.save(bundle, bad_path)
                    with self.assertRaises(ValueError):
                        chat.load(bad_path, "cpu")

            data = b"checkpoint-stream-" * 100000 + b"tail"
            streamed = root / "streamed.pt"
            streamed.write_bytes(data)
            self.assertEqual(
                chat.checkpoint_identity(streamed),
                hashlib.sha256(data).hexdigest(),
            )

    @torch.no_grad()
    def test_profiles_roundtrip_continuation_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = RecurrentModel(vocab=11, width=6, context=3).eval()
            ids = torch.randint(11, (9, 1))
            prefix, suffix = ids[:5], ids[5:]
            full_logits, _ = model(ids)
            _, prefix_state = model(prefix)
            db = chat.Profiles(Path(tmp) / "profiles", identity="checkpoint-A")
            user = "../用户/alice"
            db.save(user, prefix_state)
            self.assertEqual(
                db.path(user).name,
                hashlib.sha256(user.encode()).hexdigest() + ".pt",
            )
            loaded = db.load(user)
            self.assertIsNotNone(loaded)
            assert_state_equal(self, prefix_state, loaded)
            suffix_logits, _ = model(suffix, loaded)
            torch.testing.assert_close(
                suffix_logits, full_logits[5:], atol=1e-6, rtol=1e-6
            )

            raw = torch.load(db.path(user), map_location="cpu", weights_only=True)
            self.assertEqual(raw["version"], 1)
            self.assertEqual(raw["identity"], "checkpoint-A")
            self.assertEqual(raw["user"], hashlib.sha256(user.encode()).hexdigest())

    def test_profiles_compacts_tensors_and_accepts_nested_containers(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = chat.Profiles(Path(tmp) / "profiles", identity="ckpt")
            base = torch.arange(1000, dtype=torch.float32)
            view = base[100:112].view(3, 4)
            transposed = base[:24].view(4, 6).t()
            grad = torch.ones(3, requires_grad=True)
            state = (
                [(view, transposed)],
                {"grad": grad, "clock": 4},
            )
            db.save("nested", state)
            loaded = db.load("nested")
            tensors = [
                (view, loaded[0][0][0]),
                (transposed, loaded[0][0][1]),
                (grad, loaded[1]["grad"]),
            ]
            for original, got in tensors:
                torch.testing.assert_close(got, original)
                self.assertFalse(got.requires_grad)
                self.assertEqual(got.device.type, "cpu")
                self.assertTrue(got.is_contiguous())
                self.assertEqual(
                    got.untyped_storage().nbytes(),
                    got.numel() * got.element_size(),
                )
            self.assertEqual(loaded[1]["clock"], 4)

            db.save("transformer", transposed)
            loaded_tensor = db.load("transformer")
            torch.testing.assert_close(loaded_tensor, transposed)
            self.assertTrue(loaded_tensor.is_contiguous())
            self.assertFalse(loaded_tensor.requires_grad)

            root = db.root
            self.assertEqual(root.stat().st_mode & 0o777, 0o700)
            self.assertEqual(db.path("nested").stat().st_mode & 0o777, 0o600)
            self.assertIsNone(db.load("missing"))

    def test_profiles_interleave_100_users_overwrite_delete(self):
        special = [
            "../alice",
            "../bob/..",
            "/abs/path",
            "用户/../名字",
            "🙂🙃",
            "with space",
            "a\\b",
            "line\nbreak",
            ".",
            "..",
        ]
        users = special + [f"user-{i}" for i in range(90)]
        self.assertEqual(len(users), 100)

        def nested(value):
            return (
                [(torch.full((2, 3), float(value)), torch.tensor([value, value + 1]))],
                {"value": torch.tensor(value), "label": value},
            )

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "profiles"
            db = chat.Profiles(root, identity="ckpt-100")
            paths = {}
            for index, user in enumerate(users):
                db.save(user, nested(index))
                path = db.path(user)
                paths[user] = path
                self.assertEqual(path.parent, root)
                self.assertEqual(
                    path.name,
                    hashlib.sha256(user.encode()).hexdigest() + ".pt",
                )
            self.assertEqual([entry.name for entry in base.iterdir()], ["profiles"])

            for index, user in enumerate(users):
                assert_state_equal(self, nested(index), db.load(user))

            db.save(users[7], nested(9999))
            assert_state_equal(self, nested(9999), db.load(users[7]))
            assert_state_equal(self, nested(6), db.load(users[6]))
            assert_state_equal(self, nested(8), db.load(users[8]))

            for index, user in enumerate(users):
                if index % 3 == 0:
                    db.delete(user)
                    self.assertIsNone(db.load(user))
                    db.delete(user)
                else:
                    value = 9999 if index == 7 else index
                    assert_state_equal(self, nested(value), db.load(user))
            self.assertEqual(root.stat().st_mode & 0o777, 0o700)
            for path in paths.values():
                if path.exists():
                    self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_profiles_reject_bad_envelopes_and_empty_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "profiles"
            db = chat.Profiles(root, identity="id-A")
            db.save("alice", [torch.tensor([1])])
            db.save("bob", [torch.tensor([2])])

            with self.assertRaises(ValueError):
                chat.Profiles(root, identity="id-B").load("alice")

            db.path("bob").write_bytes(db.path("alice").read_bytes())
            with self.assertRaises(ValueError):
                db.load("bob")

            path = db.path("bad")
            digest = hashlib.sha256(b"bad").hexdigest()
            cases = [
                ([(torch.tensor([1]),)], {"x": torch.tensor([2])}),
                {"slots": torch.tensor([1])},
                {"version": 1, "identity": "id-A", "user": digest},
                {
                    "version": 2,
                    "identity": "id-A",
                    "user": digest,
                    "state": [torch.tensor([1])],
                },
                {
                    "version": True,
                    "identity": "id-A",
                    "user": digest,
                    "state": [torch.tensor([1])],
                },
                {
                    "version": 1,
                    "identity": "id-A",
                    "user": "wrong",
                    "state": [torch.tensor([1])],
                },
                {
                    "version": 1,
                    "identity": "id-A",
                    "user": digest,
                    "state": [torch.tensor([1])],
                    "extra": 1,
                },
                {
                    "version": 1,
                    "identity": "id-A",
                    "user": digest,
                    "state": ["text"],
                },
                {
                    "version": 1,
                    "identity": "id-A",
                    "user": digest,
                    "state": {1: torch.tensor([1])},
                },
                {
                    "version": 1,
                    "identity": "id-A",
                    "user": digest,
                    "state": PickledPayload(),
                },
            ]
            for case in cases:
                torch.save(case, path)
                with self.assertRaises(ValueError):
                    db.load("bad")
            path.write_bytes(b"corrupt profile")
            with self.assertRaises(ValueError):
                db.load("bad")

            for user in ("", None):
                with self.assertRaises(ValueError):
                    db.path(user)
                with self.assertRaises(ValueError):
                    db.save(user, [torch.tensor([1])])
                with self.assertRaises(ValueError):
                    db.load(user)
                with self.assertRaises(ValueError):
                    db.delete(user)

    def test_failed_save_preserves_prior_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "profiles"
            db = chat.Profiles(root, identity="ckpt")
            old = [torch.tensor([1.0, 2.0])]
            db.save("user", old)
            target = db.path("user")
            before = target.read_bytes()

            with mock.patch.object(
                chat.torch, "save", side_effect=RuntimeError("save failed")
            ):
                with self.assertRaises(RuntimeError):
                    db.save("user", [torch.tensor([9.0])])
            self.assertEqual(target.read_bytes(), before)
            assert_state_equal(self, old, db.load("user"))
            self.assertEqual({entry.name for entry in root.iterdir()}, {target.name})

            def partial_save(obj, handle):
                handle.write(b"partial data")
                raise RuntimeError("disk full")

            with mock.patch.object(chat.torch, "save", side_effect=partial_save):
                with self.assertRaises(RuntimeError):
                    db.save("user", [torch.tensor([9.0])])
            self.assertEqual(target.read_bytes(), before)
            assert_state_equal(self, old, db.load("user"))
            self.assertEqual({entry.name for entry in root.iterdir()}, {target.name})

            with mock.patch.object(
                chat.os, "replace", side_effect=OSError("replace failed")
            ):
                with self.assertRaises(OSError):
                    db.save("user", [torch.tensor([9.0])])
            self.assertEqual(target.read_bytes(), before)
            assert_state_equal(self, old, db.load("user"))
            self.assertEqual({entry.name for entry in root.iterdir()}, {target.name})

            with self.assertRaises(ValueError):
                db.save("user", {"bad": PickledPayload()})
            self.assertEqual(target.read_bytes(), before)
            assert_state_equal(self, old, db.load("user"))
            self.assertEqual({entry.name for entry in root.iterdir()}, {target.name})

    def test_generate_scripted_early_eos_recomputes_prefix(self):
        script = [1] * 32
        script[2] = 3
        script[3] = 4
        script[4] = 0
        for index in range(5, len(script)):
            script[index] = 5
        model = ScriptedModel(script, vocab=8, context=4)
        codec = ToyCodec(end=0)
        prompt = [1, 2]
        _, expected_state = model(
            torch.tensor(prompt + [3, 4, 0], dtype=torch.long).reshape(-1, 1)
        )
        model.calls.clear()
        model.inference.clear()

        answer, state = chat.generate(
            model, codec, prompt, limit=10, temperature=0
        )
        self.assertEqual(answer, "3,4")
        self.assertEqual(codec.decoded, [[3, 4]])
        assert_state_equal(self, expected_state, state)
        self.assertEqual(
            [call.reshape(-1).tolist() for call in model.calls[-3:]],
            [[3], [4], [0]],
        )
        self.assertTrue(all(model.inference))

    def test_generate_scripted_cap_appends_eos_once(self):
        script = [2] * 64
        model = ScriptedModel(script, vocab=8, context=4)
        codec = ToyCodec(end=9)
        prompt = [1, 1, 1]
        response = [2] * 19
        _, expected_state = model(
            torch.tensor(prompt + response + [9], dtype=torch.long).reshape(-1, 1)
        )
        model.calls.clear()

        answer, state = chat.generate(
            model, codec, prompt, limit=19, temperature=0
        )
        self.assertEqual(answer, ",".join(str(2) for _ in range(19)))
        self.assertEqual(codec.decoded, [response])
        assert_state_equal(self, expected_state, state)
        history = state[0][0][0].reshape(-1).tolist()
        self.assertEqual(history[-1], 9)
        self.assertEqual(history.count(9), 1)
        self.assertEqual(len(history), len(prompt) + 19 + 1)

    def test_generate_scripted_eos_on_limit_not_duplicated(self):
        script = [2] * 32
        script[2] = 7
        script[3] = 8
        script[4] = 9
        model = ScriptedModel(script, vocab=10, context=4)
        codec = ToyCodec(end=9)
        prompt = [1, 1]
        _, expected_state = model(
            torch.tensor(prompt + [7, 8, 9], dtype=torch.long).reshape(-1, 1)
        )
        model.calls.clear()
        answer, state = chat.generate(
            model, codec, prompt, limit=3, temperature=0
        )
        self.assertEqual(answer, "7,8")
        self.assertEqual(codec.decoded, [[7, 8]])
        assert_state_equal(self, expected_state, state)
        history = state[0][0][0].reshape(-1).tolist()
        self.assertEqual(history.count(9), 1)

    def test_generate_prefill_chunks_and_initial_eos(self):
        script = [6] * 32
        script[8] = 5
        model = ScriptedModel(script, vocab=8, context=3)
        codec = ToyCodec(end=5)
        prompt = [1, 2, 3, 4, 5, 6, 7, 1]
        _, expected_state = model(
            torch.tensor(prompt + [5], dtype=torch.long).reshape(-1, 1)
        )
        model.calls.clear()

        answer, state = chat.generate(
            model, codec, prompt, limit=5, temperature=0
        )
        self.assertEqual(answer, "")
        self.assertEqual(codec.decoded, [[]])
        self.assertEqual(
            [call.reshape(-1).tolist() for call in model.calls[:3]],
            [[1, 2, 3], [4, 5, 6], [7, 1]],
        )
        self.assertEqual(model.calls[-1].reshape(-1).tolist(), [5])
        assert_state_equal(self, expected_state, state)

    def test_generate_greedy_and_sampled_topk(self):
        vocab = 50
        scores = torch.linspace(-3.0, 2.0, vocab)
        scores[42] = 5.0
        table = scores.unsqueeze(0).repeat(32, 1)
        model = ScriptedModel(vocab=vocab, context=8, table=table)
        codec = ToyCodec(end=60)

        answer, _ = chat.generate(model, codec, [1], limit=1, temperature=0)
        self.assertEqual(answer, "42")

        model.calls.clear()
        torch.manual_seed(123)
        expected_values, expected_indices = scores.topk(min(40, vocab))
        sample = torch.multinomial((expected_values / 0.7).softmax(0), 1)
        expected = int(expected_indices[sample])
        torch.manual_seed(123)
        answer, _ = chat.generate(model, codec, [1], limit=1, temperature=0.7)
        self.assertEqual(answer, str(expected))
        top = set(int(i) for i in expected_indices)
        self.assertIn(expected, top)

    def test_cli_stdin_turns_persistence_eof_interrupt_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "chat.pt"
            ckpt.write_bytes(b"streamed checkpoint bytes" * 1000)
            codec = ToyCodec(end=0)
            user = "../用户/alice"
            prompt1 = codec.prompt("hello")
            prompt2 = codec.prompt("again")
            table = torch.zeros((96, 8))
            table[:, 6] = 10.0
            table[len(prompt1), :] = 0
            table[len(prompt1), 2] = 10.0
            table[len(prompt1) + 1, :] = 0
            table[len(prompt1) + 1, 3] = 10.0
            second_start = len(prompt1) + 3 + len(prompt2)
            table[second_start, :] = 0
            table[second_start, 4] = 10.0
            table[second_start + 1, :] = 0
            table[second_start + 1, 5] = 10.0
            model = ScriptedModel(vocab=8, context=4, table=table)

            _, expected1 = model(
                torch.tensor(prompt1 + [2, 3, 0], dtype=torch.long).reshape(-1, 1)
            )
            _, expected2 = model(
                torch.tensor(prompt2, dtype=torch.long).reshape(-1, 1), expected1
            )
            _, expected2 = model(
                torch.tensor([4, 5, 0], dtype=torch.long).reshape(-1, 1), expected2
            )
            model.calls.clear()
            model.inference.clear()

            root = Path(str(ckpt) + ".users")
            profile_path = root / (
                hashlib.sha256(user.encode()).hexdigest() + ".pt"
            )
            snapshots = {}
            turn = 0

            def fake_input(prompt=""):
                nonlocal turn
                if turn == 1:
                    snapshots["first"] = profile_path.read_bytes()
                if turn == 2:
                    snapshots["second"] = profile_path.read_bytes()
                    raise EOFError
                text = ["hello", "again"][turn]
                turn += 1
                return text

            argv = [
                "tron3.chat",
                "--ckpt",
                str(ckpt),
                "--device",
                "cpu",
                "--user",
                user,
                "--limit",
                "2",
                "--temperature",
                "0",
            ]
            out = io.StringIO()
            with mock.patch.object(sys, "argv", argv), mock.patch(
                "builtins.input", side_effect=fake_input
            ), mock.patch.object(
                chat, "load", return_value=(model, codec)
            ) as load_mock, contextlib.redirect_stdout(out):
                chat.main()

            self.assertEqual(load_mock.call_count, 1)
            self.assertEqual(load_mock.call_args[0][0], str(ckpt))
            self.assertEqual(load_mock.call_args[0][1], "cpu")
            self.assertIn("Tron: 2,3", out.getvalue())
            self.assertIn("Tron: 4,5", out.getvalue())
            self.assertEqual(codec.decoded, [[2, 3], [4, 5]])
            self.assertNotEqual(snapshots["first"], snapshots["second"])
            first_raw = torch.load(
                io.BytesIO(snapshots["first"]), weights_only=True
            )
            self.assertEqual(
                first_raw["identity"], chat.checkpoint_identity(ckpt)
            )
            assert_state_equal(self, expected1, first_raw["state"])
            profiles = chat.Profiles(
                root, identity=chat.checkpoint_identity(ckpt)
            )
            assert_state_equal(self, expected2, profiles.load(user))
            second_raw = torch.load(
                io.BytesIO(snapshots["second"]), weights_only=True
            )
            assert_state_equal(self, expected2, second_raw["state"])

            before = profile_path.read_bytes()
            for error in (EOFError, KeyboardInterrupt):
                def stop_input(prompt="", error=error):
                    raise error

                with mock.patch.object(sys, "argv", argv), mock.patch(
                    "builtins.input", side_effect=stop_input
                ), mock.patch.object(
                    chat, "load", return_value=(model, codec)
                ):
                    self.assertIsNone(chat.main())
                self.assertEqual(profile_path.read_bytes(), before)

            delete_argv = [
                "tron3.chat",
                "--ckpt",
                str(ckpt),
                "--user",
                user,
                "--delete",
            ]
            with mock.patch.object(sys, "argv", delete_argv), mock.patch.object(
                chat, "load", side_effect=AssertionError("load during delete")
            ), mock.patch.object(
                chat, "generate", side_effect=AssertionError("generate during delete")
            ):
                self.assertIsNone(chat.main())
                self.assertFalse(profile_path.exists())
                self.assertIsNone(chat.main())


if __name__ == "__main__":
    unittest.main()
