"""Explicit opt-in download; refuses to run outside an Apple Silicon Mac."""
import gzip
import hashlib
from pathlib import Path
import platform
import sys
import urllib.request

FILES = {
    'train-images-idx3-ubyte.gz': 'f68b3c2dcbeaaa9fbdd348bbdeb94873',
    'train-labels-idx1-ubyte.gz': 'd53e105ee54ea40749a09fcbcd1e9432',
    't10k-images-idx3-ubyte.gz': '9fb629c4189551a2d022fa330f9573f3',
    't10k-labels-idx1-ubyte.gz': 'ec29112dd5afa0611ce80d1b7f02629c',
}


def main():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise SystemExit('MNIST download is permitted only on an Apple Silicon Mac')
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = root / name
        if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == digest:
            continue
        print(f'Downloading {name}', flush=True)
        with urllib.request.urlopen('https://ossci-datasets.s3.amazonaws.com/mnist/' + name, timeout=60) as response:
            data = response.read()
        if hashlib.md5(data).hexdigest() != digest:
            raise ValueError(f'checksum mismatch: {name}')
        gzip.decompress(data)  # Validate the compressed stream before writing.
        path.write_bytes(data)


if __name__ == '__main__':
    main()
