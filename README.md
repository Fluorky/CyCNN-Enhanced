# CyCNN-Enhanced

Modernized and performance-oriented implementation of **Cylindrical Convolutional Neural Networks (CyCNNs)** based on the original `mcrl/CyCNN` project.

CyCNN-Enhanced preserves the original CyCNN architectures and the legacy CUDA implementation while extending the project with a modern PyTorch/CUDA runtime, improved experiment handling, reproducibility controls, and an experimental PyTorch/cuDNN implementation of cylindrical convolution designed for current NVIDIA GPUs.

The current optimization work has been tested primarily on an **NVIDIA GeForce RTX 5070 Ti 16 GB**.

**2.0.0.** See the [release validation and limitations](docs/v2-release.md).

## Main features

- Baseline architectures: VGG, ResNet
- Cylindrical architectures: CyVGG, CyResNet
- Two `CyConv2d` execution backends:
  - `legacy` — corrected custom CUDA implementation (default FP32)
  - `torch` — alternative PyTorch/cuDNN implementation (FP32 and optional BF16)
- `linearpolar` and `logpolar` transforms
- Docker-based GPU environment
- CIFAR-10, CIFAR-100, MNIST and SVHN support
- Custom IDX/NPY dataset support
- Configurable DataLoader workers and prefetching
- Deterministic train/validation split
- Reproducible random seeds
- BF16 automatic mixed precision
- Optional `channels_last`
- Optional `torch.compile`
- Optional polar-transform caching
- Checkpoint saving/loading
- Confusion-matrix export
- GPU memory and epoch-time reporting

## CyConv2d backends

### Legacy backend

```bash
--cyconv-backend legacy
```

This is the default FP32 backend. It retains the original CUDA forward path, with a corrected generic input-gradient kernel and dynamically sized workspace capped at 4 GiB. Historical checkpoints are preserved; the corrected training trajectory may differ from older runs.

### PyTorch/cuDNN backend

```bash
--cyconv-backend torch
```

Features:

- avoids the custom Winograd workspace;
- optional BF16 automatic mixed precision and `channels_last`;
- optional `torch.compile` (not part of the V1.4 synthetic timing gate).

The supplied GPU run passed all 71 V1.4 tests, including the covered FP32
forward/backward cases, exact generic-kernel gradient comparisons and BF16
smoke tests. This is not a proof of equivalence for all geometries, full
training trajectories or historical accuracy. The relative performance
depends on model, batch size and precision; see the [measured V1.4 results](docs/v2-release.md).

## Docker

See the [Docker manual](cycnn/README-docker.md) for all image variants,
runtime requirements, and troubleshooting. Run the following commands
from the repository root:

```bash
docker build -t cycnn:gpu-light -f Dockerfile.light .
mkdir -p data cycnn/logs cycnn/saves
```

Recommended image:

```text
cycnn:gpu-light
```

Example:

```bash
docker run --rm --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "$PWD/cycnn:/app/cycnn" \
  -v "$PWD/data:/app/cycnn/data" \
  -w /app/cycnn \
  cycnn:gpu-light \
  python3 main.py \
    --model cyresnet56 \
    --train \
    --dataset cifar100 \
    --polar-transform linearpolar \
    --batch-size 384 \
    --num-epochs 1 \
    --num-workers 8 \
    --prefetch-factor 2 \
    --seed 42 \
    --cyconv-backend torch \
    --amp \
    --channels-last \
    --compile \
    --compile-mode reduce-overhead
```

The source and data mounts allow Python-only changes to be tested without rebuilding the image. Logs and checkpoints are written to the mounted `cycnn/` directory. Rebuild the image when changing dependencies or the CUDA extension.

## Performance-oriented training

### BF16

Enable with:

```bash
--amp
```

### Channels-last

Enable with:

```bash
--channels-last
```

This is intended for the `torch` backend.

### torch.compile

Enable with:

```bash
--compile
```

Available modes:

```text
default
reduce-overhead
max-autotune
```

Example:

```bash
--compile --compile-mode reduce-overhead
```

The model is moved to CUDA before compilation. Parameters and registered buffers, including BatchNorm running statistics, are validated before compilation.

### Compilation overhead

`torch.compile` has a significant cold-start cost. For short smoke tests it may be faster to run without compilation. For longer training runs, the compilation cost is amortized across subsequent epochs.

## Exploratory RTX 5070 Ti configuration

```bash
docker run --rm --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "$PWD/cycnn:/app/cycnn" \
  -v "$PWD/data:/app/cycnn/data" \
  -w /app/cycnn \
  cycnn:gpu-light \
  python3 main.py \
    --model cyresnet56 \
    --train \
    --dataset cifar100 \
    --polar-transform linearpolar \
    --batch-size 384 \
    --num-epochs 100 \
    --num-workers 8 \
    --prefetch-factor 2 \
    --seed 42 \
    --cyconv-backend torch \
    --amp \
    --channels-last \
    --compile \
    --compile-mode reduce-overhead
```

## Earlier exploratory performance results

The following exploratory measurements were recorded during local optimization
on the RTX 5070 Ti. They compare configurations of the experimental PyTorch
backend. The V1.4 gate subsequently verified the covered layer cases and a separate
synthetic-step workload, which is not comparable to these earlier epoch
timings. Accuracy comparisons and full-training reproduction remain separate.

Test configuration:

```text
GPU: NVIDIA GeForce RTX 5070 Ti 16 GB
Model: CyResNet56
Dataset: CIFAR-100
Transform: LinearPolar
Backend: torch
```

| Configuration | Epoch time |
|---|---:|
| FP32, batch 512 | 10.84 s |
| BF16, batch 512 | 9.81 s |
| BF16 + channels_last, batch 512 | 9.40 s |
| BF16 + channels_last + compile, batch 512 | ~2.78 s steady-state |
| BF16 + channels_last + compile, batch 384 | **~2.68 s steady-state** |

Compiled timings exclude the initial compilation/warm-up phase. The epoch timer includes training, validation, scheduler work, and any checkpoint write (plus optional testing when enabled). CUDA synchronization is performed at the timing boundaries.

The earlier reported steady-state throughput was approximately:

```text
16.7k training images/s
```

at batch size 384.

See [performance notes](docs/performance-notes.md) for additional local tuning observations.

## Batch-size tuning

| Batch | Steady-state epoch time |
|---:|---:|
| 256 | ~2.98 s |
| 384 | **~2.68 s** |
| 512 | ~2.78 s |
| 768 | ~2.89 s |
| 1024 | ~3.03 s |
| 1536 | ~3.38 s |

Batch size 384 currently provides the best measured throughput for this workload.

Larger batches are not automatically better training configurations because they reduce the number of optimizer updates per epoch and may require learning-rate or schedule changes.

## Polar-transform cache

Enable with:

```bash
--cache-polar
```

Additional options:

```bash
--cache-workers 16
--cache-batch-size 512
--rebuild-polar-cache
```

Cached data is stored under:

```text
data/.cycnn_cache/
```

For CIFAR-100, the cached LinearPolar training dataset is approximately 586 MiB.

Caching did not improve throughput for the current 32×32 CIFAR-100 workload. It remains available for future larger-resolution experiments.

Caching is intentionally blocked together with random augmentation because changing the order

```text
augmentation -> polar mapping
```

would change the experimental procedure.

## Reproducibility

Use:

```bash
--seed 42
```

The seed is applied to Python, NumPy, PyTorch CPU/CUDA RNGs, train/validation split and training-data shuffling.

Full bitwise determinism is not enabled by default because deterministic CUDA algorithms can reduce performance. The seeded split operates on dataset entries. Merged rotation datasets may contain different rotations of the same source image in training and validation.

Historical experiment results were obtained with an earlier revision. Record the seed,
backend and optimization options for new experiments. Preserve existing historical
results and use the
[Rotated Datasets Evaluation Pipeline](https://github.com/Fluorky/Rotated-datasets-evaluation-pipeline)
for their analysis.

## Checkpoints

Models are saved under:

```text
saves/
```

Example PyTorch-backend checkpoint:

```text
saves/cifar100-cyresnet56-linearpolar_torch.pt
```

## Experimental status

The following functionality should currently be considered experimental:

- PyTorch/cuDNN `CyConv2d` backend;
- `torch.compile` execution path;
- polar-transform caching;
- performance presets tuned for modern NVIDIA GPUs.

The covered numerical contracts have passed on the supplied WSL GPU run. Accuracy, complete training trajectories, untested geometries and compiled execution still need separate validation before making claims of scientific interchangeability.

## Scenario execution and resume

The four historical dataset launchers use one shared execution routine. Run
from the repository root to inspect the plan without launching training:

```bash
python3 cycnn/launcher_GTSRB_RGB.py --dry-run
```

See [experiment integrity](docs/experiment-integrity.md) for resume policies,
safe output locations, and recovery of failed jobs. Existing datasets and
historical experiment artifacts are preserved by default.

## Testing

Run the CPU-only experiment contracts with NumPy installed:

```bash
cd cycnn
python -m unittest discover -s tests -p test_experiment_integrity.py -v
```

The GPU release gate exercises numerical backend comparisons, deterministic
cache contracts, benchmark reporting and offline CLI training/checkpoint
evaluation. See [release validation](docs/v2-release.md) for commands.
The V2.0 RC1 GPU run passed all 75 tests, including the four CLI smoke
cases. Repeat the release gate for the final stable image before tagging.

## Upstream project

CyCNN-Enhanced is based on the original [mcrl/CyCNN](https://github.com/mcrl/CyCNN) project. The original implementation introduced the cylindrical convolution and CyCNN architectures.

CyCNN-Enhanced focuses on modernization, reproducible execution, evaluation support, current CUDA/PyTorch compatibility, and improved computational efficiency on contemporary hardware.

Backend and cache validation: see [docs/backend-cache-validation.md](docs/backend-cache-validation.md).

Synthetic backend performance protocol: [docs/backend-benchmark.md](docs/backend-benchmark.md).
