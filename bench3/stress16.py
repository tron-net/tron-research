"""Small independent 100k one-shot probe, reusing the paired training recipe."""

import itertools
import json
import time

import numpy as np
import torch

from tron3.event16 import SIZES, Control, Tron

from .events16 import TASKS, TEST, phrase, tensor
from .round16 import ARMS, OUT, SEEDS, evaluate, train


@torch.inference_mode()
def probe(m, seed, arm):
    r = np.random.default_rng(70000 + seed)
    key = r.choice(TEST, 3)
    kind = np.arange(3)
    y = r.integers(8, size=3)
    teach = phrase(r, key, kind, y)[:, None]
    query = tensor(phrase(r, key, kind, y, True)[:, None], "cpu")
    shape = (3, 100000)
    gap = phrase(
        r,
        (key[:, None] + r.integers(1, 256, size=shape)) % 256,
        r.integers(3, size=shape),
        r.integers(8, size=shape),
    )
    state = m.feed(tensor(np.concatenate((teach, gap), 1), "cpu"), None, arm)
    pred = m.ask(state, query)[:, 0].argmax(-1).numpy()
    return pred == (y ^ (kind == 2)), state.numel() * state.element_size() // 3


def main(seeds=SEEDS):
    torch.set_num_threads(1)
    out = OUT / "mixed"
    out.mkdir(parents=True, exist_ok=True)
    for size, seed, arm in itertools.product(SIZES, seeds, ARMS):
        path = out / f"{size}-{seed}-{arm}.jsonl"
        if path.exists():
            continue
        start = time.monotonic()
        torch.manual_seed(seed)
        m = Tron(size) if arm == "tron" else Control(size, arm)
        if arm == "tron":
            m.load_state_dict(
                torch.load((OUT / path.name).with_suffix(".pt"), weights_only=True)[
                    "weights"
                ]
            )
            m.eval().requires_grad_(False)
        else:
            train(m, seed, 640, 24 * size * 40, "cpu")
        base = json.loads((OUT / path.name).read_text().splitlines()[0])
        info = {
            k: base[k]
            for k in ("size", "seed", "steps", "device", "flops", "params", "reps")
        }
        cuts = [arm] + (
            ["add", "mute", "off"] if size == 200000 and arm == "tron" else []
        )
        rows = [
            dict(**info, arm=cut, **row)
            for cut in cuts
            for row in evaluate(m, cut, seed, 3, "cpu", mixed=True)
        ]
        ok, state_bytes = probe(m, seed, arm)
        seconds = time.monotonic() - start
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            "".join(json.dumps(dict(**v, seconds=seconds)) + "\n" for v in rows)
            + "".join(
                json.dumps(
                    {
                        "size": size,
                        "seed": seed,
                        "arm": arm,
                        "gap": 100000,
                        "shots": 1,
                        "n": 1,
                        "task": task,
                        "state_bytes": state_bytes,
                        "accuracy": int(hit),
                        "seconds": seconds,
                    }
                )
                + "\n"
                for task, hit in zip(TASKS, ok)
            )
        )
        tmp.replace(path)
        print(path, seconds, flush=True)


if __name__ == "__main__":
    main()
