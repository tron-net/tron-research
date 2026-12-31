"""Local single-writer profiles. Use a private directory per checkpoint."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import torch
from mind.filters import Codec

from .model import Settings, Tron3


PROFILE_VERSION = 1
_BLOCK_TOKENS = 16


def load(path, device):
    """Load a validated Tron3 checkpoint bundle."""
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict):
        raise ValueError("Checkpoint bundle must be a dict")
    if any(key not in bundle for key in ("config", "weights", "codec")):
        raise ValueError("Checkpoint requires config, weights and codec")
    config = bundle["config"]
    weights = bundle["weights"]
    spec = bundle["codec"]
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config must be a dict")
    if not isinstance(weights, dict):
        raise ValueError("Checkpoint weights must be a dict")
    if spec is not None and not isinstance(spec, str):
        raise ValueError("Checkpoint codec spec must be a string or None")
    try:
        model = Tron3(Settings(**config))
        model.load_state_dict(weights)
        codec = Codec(spec)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Malformed checkpoint bundle") from exc
    return model.to(device).eval(), codec


def checkpoint_identity(path):
    """Stream a checkpoint once and return its SHA256 identity."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _map_state(value, fn, active=None, depth=0):
    """Validate tensor-only state containers and transform tensor leaves."""
    if isinstance(value, torch.Tensor):
        return fn(value)
    if type(value) is int:
        return value
    if depth > 64:
        raise ValueError("State nesting is too deep")
    if active is None:
        active = set()
    if type(value) not in (tuple, list, dict):
        raise ValueError("Profile state contains an unsupported value")
    marker = id(value)
    if marker in active:
        raise ValueError("Profile state contains a cycle")
    active.add(marker)
    try:
        if type(value) is tuple:
            return tuple(_map_state(item, fn, active, depth + 1) for item in value)
        if type(value) is list:
            return [_map_state(item, fn, active, depth + 1) for item in value]
        result = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("Profile state dict keys must be strings")
            result[key] = _map_state(item, fn, active, depth + 1)
        return result
    finally:
        active.remove(marker)


def _compact_cpu(tensor):
    tensor = tensor.detach()
    if tensor.device.type != "cpu":
        tensor = tensor.to("cpu")
    if tensor.is_contiguous():
        return tensor.clone()
    return tensor.contiguous()


def _to_device(tensor, device):
    tensor = tensor.detach()
    if torch.device(device).type == "cpu":
        return tensor
    return tensor.to(device)


class Profiles:
    def __init__(self, root, *, identity=""):
        if not isinstance(identity, str):
            raise ValueError("Identity must be a string")
        self.root = Path(root)
        self.identity = identity
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)

    @staticmethod
    def _digest(user):
        if not isinstance(user, str) or not user:
            raise ValueError("Empty user")
        return hashlib.sha256(user.encode()).hexdigest()

    def path(self, user):
        return self.root / (self._digest(user) + ".pt")

    def save(self, user, state):
        digest = self._digest(user)
        path = self.root / (digest + ".pt")
        clean = _map_state(state, _compact_cpu)
        envelope = {
            "version": PROFILE_VERSION,
            "identity": self.identity,
            "user": digest,
            "state": clean,
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.root, prefix=".tmp-", suffix=".pt", delete=False
            ) as handle:
                temporary = Path(handle.name)
                torch.save(envelope, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _validate(self, raw, digest):
        if type(raw) is not dict:
            raise ValueError("Malformed profile envelope")
        if set(raw) != {"version", "identity", "user", "state"}:
            raise ValueError("Malformed profile envelope")
        version = raw["version"]
        if type(version) is not int or version != PROFILE_VERSION:
            raise ValueError("Unsupported profile version")
        identity = raw["identity"]
        if type(identity) is not str or identity != self.identity:
            raise ValueError("Checkpoint identity mismatch")
        stored_user = raw["user"]
        if type(stored_user) is not str or stored_user != digest:
            raise ValueError("Profile user mismatch")
        return _map_state(raw["state"], lambda tensor: tensor.detach())

    def load(self, user, device="cpu"):
        digest = self._digest(user)
        path = self.root / (digest + ".pt")
        if not path.exists():
            return None
        try:
            raw = torch.load(path, map_location="cpu", weights_only=True)
        except FileNotFoundError:
            return None
        except Exception as exc:
            raise ValueError("Malformed or unsafe profile file") from exc
        state = self._validate(raw, digest)
        return _map_state(state, lambda tensor: _to_device(tensor, device))

    def delete(self, user):
        self.path(user).unlink(missing_ok=True)


@torch.inference_mode()
def _next_token(logits, temperature):
    scores = logits.float()
    if temperature > 0:
        count = min(40, scores.numel())
        values, indices = scores.topk(count)
        sample = torch.multinomial((values / temperature).softmax(0), 1)
        return indices[sample]
    return scores.argmax().view(1)


@torch.inference_mode()
def generate(model, codec, prompt, state=None, limit=96, temperature=.65):
    weight = getattr(getattr(model, "embedding", None), "weight", None)
    device = (
        weight.device
        if isinstance(weight, torch.Tensor)
        else next(model.parameters()).device
    )
    ids = torch.as_tensor(prompt, dtype=torch.long, device=device).reshape(-1, 1)
    if ids.shape[0] == 0:
        raise ValueError("Empty prompt")
    logits = None
    for part in ids.split(model.cfg.context):
        logits, state = model(part, state)

    output = []
    produced = 0
    while produced < limit:
        block = min(_BLOCK_TOKENS, limit - produced)
        incoming = state
        tokens = []
        work_state = state
        current = logits
        for _ in range(block):
            token = _next_token(current[-1, 0], temperature)
            tokens.append(token)
            current, work_state = model(token[:, None], work_state)
        block_tensor = torch.cat(tokens)
        block_ids = block_tensor.cpu().tolist()
        stop = next(
            (i for i, token in enumerate(block_ids) if token == codec.end), None
        )
        if stop is not None:
            output.extend(block_ids[:stop])
            if stop == block - 1:
                state = work_state
            else:
                state = incoming
                for index in range(stop + 1):
                    _, state = model(block_tensor[index : index + 1, None], state)
            return codec.decode(output), state
        output.extend(block_ids)
        produced += block
        state = work_state
        logits = current

    eos = torch.full((1, 1), codec.end, dtype=torch.long, device=device)
    _, state = model(eos, state)
    return codec.decode(output), state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--user", default="default")
    parser.add_argument("--delete", action="store_true")
    parser.add_argument("--limit", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=.65)
    args = parser.parse_args()
    root = args.ckpt + ".users"
    if args.delete:
        Profiles(root).delete(args.user)
        return
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    identity = checkpoint_identity(args.ckpt)
    profiles = Profiles(root, identity=identity)
    model, codec = load(args.ckpt, args.device)
    state = profiles.load(args.user, args.device)
    try:
        while True:
            try:
                prompt = input("User: ")
            except (EOFError, KeyboardInterrupt):
                return
            answer, state = generate(
                model,
                codec,
                codec.prompt(prompt),
                state,
                args.limit,
                args.temperature,
            )
            profiles.save(args.user, state)
            print("Tron:", answer.encode(errors="backslashreplace").decode())
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
