# Tron MNIST

This experiment has **not** established an MNIST record. The new Tron columns have not been run on MNIST or an Apple Silicon Mac. The previous implementation is retained as the **kNN episodic baseline**: it stores one key per training image and scans those keys at inference. It is not the fixed-size Tron model and cannot claim a Tron speed record.

## Model

The input is deskewed and centered, then averaged into a 14×14 field. Each field site has four learned nearest-neighbor lateral connections; borders are clamped. Each of ten classes has a fixed number of plastic columns. Every column has a fixed number of field-site roots with learned weights; the root locations are initialized randomly. Sparse, class-local winner-take-all routing chooses the target column, and the global winning column predicts the label. Scores are squared-distance-like matches to learned column synapses, with sparse roots expanded temporarily for matrix multiplication. This scans a fixed number of columns, not the training examples. There are no convolutional layers, attention, plain MLP classifier, pretrained weights, or gradients.

Each mini-batch updates the winning target columns with a local corrective delta toward their mean presynaptic field activity. A decaying eligibility trace accumulates global-winner activity signed by +1 for a correct label and -1 for an incorrect label; it modulates a second update to the corresponding synapses. The lateral connections learn to predict each site's activity from its neighbors. Every four batches, each column prunes its least-used root and grows a root at a neighbor of its most-used site, resetting the affected trace and replay entries. Every four batches the optional sleep mechanism replays the mean of four stored **aggregate synaptic updates**, not individual images. The batch updates use frozen pre-update scores within each batch. This is a task-specific implementation inspired by Tron field, delta, routing, modulation and sleep concepts; it does not invoke the Tron3 language-model modules.

All persistent tensor state, including root indices, weights, eligibility, usefulness, four replay updates, lateral weights and neighbor indices, is counted. The selected larger configuration has 83,488 tensor numbers (0.361 MiB), regardless of how many examples are trained on; the limit is 2 million. Temporary batches, the input dataset, permutation and inference workspaces are not learned state and are excluded. No training images are retained in the learned state. Initialization, allocation and schedule creation occur before the timer; all data-dependent field computation, plasticity, rewiring and sleep happen inside it.

## Protocol and limitations

* The local IDX loader never downloads. Training images are divided using split seed 1729; the default 5,000-example holdout alone selects the configuration, independently for each reported seed. The Tron grid is 8 columns/class × 32 roots and 16 × 64, with batch 256, delta rate 0.35 and reward rate 0.08. All mechanisms are enabled during selection. The kNN grid is 14×14 with edge weights 0 and 0.5, k=1 or 3; accuracy mode also tries 28×28 without edges. Ties follow grid order. Every trial, seed, and selected configuration is written to JSON and the report.
* Each final run initializes anew and trains on all 60,000 training images in a seed-specific order. Speed and accuracy do one full pass. Frontier uses fixed increasing prefixes; synchronized segment times are summed and test evaluation is outside the training timer. Segmentation changes the early minibatches and thus may change the learning trajectory. Threshold times are sampled upper bounds; budget scores are the last sample at or before the budget. No test score affects configuration, seed, or stopping decisions.
* The ablation run trains four independent models with the **same** full-model holdout-selected configuration and seed: full, rewiring off, reward modulation off, and sleep off. `validation_accuracy` in each arm describes the full model used for selection, not a separately measured ablation validation score. The report and JSON contain all four outcomes.
* Training and inference are synchronized and timed separately. Inference measures the model's prediction pass and is reported as ms per 10,000 examples, normalized from the actual count when it differs from 10,000. The comparison includes both costs. [mnistmaxxing](https://github.com/diegoasua/mnistmaxxing) reports 99.33% in 0.976–0.998 seconds training on an M2 MacBook Air, with seed 8 selected in a speedrun search; its inference time is unavailable in that report, so an end-to-end comparison is not established. Matching sample counts do not prove dataset identity. PyTorch version, device, and platform are recorded; same-hardware claims require verifying the Mac model and repeated fresh-process runs.
* The kNN baseline's learned storage grows linearly and prediction scans all occupied slots. Its timing is included for context only; it can be slow and memory-intensive on a full MNIST run. The 8 GB Mac target, MPS compatibility and MNIST performance have not been verified here. Synthetic results are not evidence of MNIST accuracy or speed.

## CPU smoke

On Linux x86_64, PyTorch 2.6.0 CPU, one thread, model seed 0 and synthetic fixture seed 123, with 1,000 train, 200 validation and 200 test images, the full Tron speed run took **19.906 ms training**, **131.127 ms/10k normalized inference**, and achieved 100% synthetic test accuracy. The kNN baseline took 7.303 ms training and 151.162 ms/10k normalized inference, also 100%. The synthetic task is intentionally easy. The full/rewiring-off/reward-off/sleep-off arms all achieved 100%; their respective training times were 19.861/19.764/19.447/19.497 ms and normalized inference times 131.084/131.906/129.902/129.091 ms/10k. These small timings are single measurements, and normalization from 200 images does not measure an actual 10,000-image pass. All configurations, checkpoints, and seed details are preserved in [smoke report](tests/tron_mnist/SMOKE_REPORT.md) and [raw results](tests/tron_mnist/smoke_results.jsonl).

Reproduce with a fresh output directory:

```bash
.venv/bin/python tests/tron_mnist/make_synthetic.py /tmp/tron-smoke-data
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHON=.venv/bin/python ./run_mnist.sh --data /tmp/tron-smoke-data --output /tmp/tron-smoke-results --device cpu --seeds 0 --validation-size 200
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests/tron_mnist -v
```

## Run on an Apple Silicon Mac

From the repository root, install Python 3 and PyTorch with MPS support. The optional download runs only on Apple Silicon and verifies checksums. Use a fresh output directory; the wrapper refuses to overwrite results.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch
PYTHON=.venv/bin/python ./run_mnist.sh --download --data data/MNIST/raw --output mnist_results --seeds 0,1,2
```

For preexisting IDX files, omit the download:

```bash
PYTHON=.venv/bin/python ./run_mnist.sh --data /path/to/MNIST/raw --output mnist_results --seeds 0,1,2
```

The wrapper runs speed, frontier and accuracy for both models, then all Tron ablations, writing `results.jsonl` and `REPORT_MNIST.md`. Auto device selection is MPS, CUDA, CPU; use `--device` to override. To run just one model and mode or intentionally append runs:

```bash
.venv/bin/python -m tron_mnist --data /path/to/MNIST/raw --output mnist_results --model tron --mode ablation --seeds 3
```
