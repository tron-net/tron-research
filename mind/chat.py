"""Interactive, stateful next-token sampling."""
import argparse

import torch

from .filters import Codec
from .model import Config, Transformer, TronChat


def load(path, device):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    # Older bundles have no architecture flag.
    control = bundle.get('transformer', bundle['weights'].get('position.weight') is not None)
    cls = Transformer if control else TronChat
    if bundle["config"].get("arm"):
        from .fast import FastConfig, FastTron
        model = FastTron(FastConfig(**bundle["config"]))
    else:
        model = cls(Config(**bundle["config"]))
    model.load_state_dict(bundle['weights'])
    return model.to(device).eval(), Codec(bundle['codec'])


@torch.inference_mode()
def generate(model, codec, prompt, state=None, limit=96, temperature=.65):
    device = model.embedding.weight.device
    ids = torch.tensor(prompt, device=device)[:, None]
    for part in ids.split(model.cfg.context):
        logits, state = model(part, state)
    output = []
    for _ in range(limit):
        scores = logits[-1, 0].float()
        if temperature > 0:
            values, indices = scores.topk(40)
            token = indices[torch.multinomial((values/temperature).softmax(0), 1)]
        else:
            token = scores.argmax().view(1)
        index = token.item()
        logits, state = model(token[:, None], state)
        if index == codec.end:
            break
        output.append(index)
    else:
        # Close the turn even if decoding reached the generation cap.
        _, state = model(ids.new_full((1, 1), codec.end), state)
    return codec.decode(output), state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--temperature', type=float, default=.65)
    parser.add_argument('--limit', type=int, default=96)
    args = parser.parse_args()
    if args.device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model, codec = load(args.ckpt, args.device)
    state = None
    while True:
        try:
            text = input('User: ')
        except (KeyboardInterrupt, EOFError):
            break
        answer, state = generate(model, codec, codec.prompt(text), state,
                                 args.limit, args.temperature)
        print('Tron:' + answer.encode(errors='backslashreplace').decode())


if __name__ == '__main__':
    main()
