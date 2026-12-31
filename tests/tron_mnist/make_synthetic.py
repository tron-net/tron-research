"""Create the deterministic, non-MNIST IDX fixture used for the CPU smoke."""
import argparse
from pathlib import Path
import struct
import torch


def save(path, value):
    shape = tuple(value.shape)
    header = struct.pack('>I', 0x800 + len(shape))
    header += struct.pack('>' + 'I' * len(shape), *shape)
    path.write_bytes(header + bytes(value.flatten().tolist()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    root = Path(parser.parse_args().output)
    root.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(123)
    for prefix, count in [('train', 1000), ('t10k', 200)]:
        labels = (torch.arange(count) % 10).byte()
        images = torch.randint(0, 16, (count, 28, 28), generator=generator, dtype=torch.uint8)
        for i in range(count):
            label = int(labels[i])
            images[i, 3 + label * 2:5 + label * 2, 5:23] = 255
            images[i, 5:23, 3 + label * 2:5 + label * 2] = 150
        save(root / (prefix + '-images-idx3-ubyte'), images)
        save(root / (prefix + '-labels-idx1-ubyte'), labels)


if __name__ == '__main__':
    main()
