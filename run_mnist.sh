#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
data="data/MNIST/raw"
output="mnist_results"
seeds="0"
device="auto"
validation_size="5000"
download=0
while (($#)); do
  case "$1" in
    --download) download=1; shift ;;
    --data) data="$2"; shift 2 ;;
    --output) output="$2"; shift 2 ;;
    --seeds) seeds="$2"; shift 2 ;;
    --device) device="$2"; shift 2 ;;
    --validation-size) validation_size="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
python="${PYTHON:-python3}"
if ((download)); then
  "$python" -m tron_mnist.download "$data"
fi
mkdir -p "$output"
if [[ -e "$output/results.jsonl" ]]; then
  echo "Refusing to overwrite $output/results.jsonl; choose a fresh --output directory." >&2
  exit 1
fi
for model in tron knn; do
  for mode in speed frontier accuracy; do
    "$python" -m tron_mnist --data "$data" --output "$output" --seeds "$seeds" --device "$device" --validation-size "$validation_size" --model "$model" --mode "$mode"
  done
done
"$python" -m tron_mnist --data "$data" --output "$output" --seeds "$seeds" --device "$device" --validation-size "$validation_size" --model tron --mode ablation
