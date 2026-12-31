"""Teach the saved round-16 memory with a small, local symbol vocabulary."""

import zlib

import numpy as np
import torch

from bench3.events16 import TEST, TRAIN, phrase, tensor
from bench3.round16 import OUT

from .event16 import Tron


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    checkpoint = torch.load(OUT / "best.pt", map_location="cpu", weights_only=True)
    model = Tron(checkpoint["size"])
    model.load_state_dict(checkpoint["weights"])
    model.eval().requires_grad_(False)
    names, symbols = [], []
    rng = np.random.default_rng(16)
    state = None
    print(f"Tron {checkpoint['size']} · seed {checkpoint['seed']} · CPU")
    print("Teach with moon = blue, correct with moon = gold, query with ? moon.")
    print(
        "Other words create distractor events. Up to 128 keys and 8 values. /quit exits."
    )
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line == "/quit":
            break
        if line.startswith("?"):
            name = line[1:].strip()
            if name not in names:
                print("Unknown key")
                continue
            q = phrase(rng, TEST[names.index(name)], 0, 0, True)
            pred = model.ask(state, tensor(q[None, None], "cpu")).argmax(-1).item()
            print(
                symbols[pred] if pred < len(symbols) else f"(unassigned symbol {pred})"
            )
            continue
        if "=" in line:
            name, value = (s.strip() for s in line.split("=", 1))
            if (
                not name
                or not value
                or (name not in names and len(names) == 128)
                or (value not in symbols and len(symbols) == 8)
            ):
                print("Expected a nonempty key and value within the vocabulary limits.")
                continue
            if name not in names:
                names.append(name)
            if value not in symbols:
                symbols.append(value)
            events = phrase(rng, TEST[names.index(name)], 0, symbols.index(value))[None]
        else:
            codes = np.array([zlib.crc32(word.encode()) for word in line.split()])
            events = phrase(rng, TRAIN[codes % 128], codes // 128 % 3, codes // 384 % 8)
        state = model.feed(tensor(events[None], "cpu"), state)
        print(f"{len(events)} event(s) read")


if __name__ == "__main__":
    main()
