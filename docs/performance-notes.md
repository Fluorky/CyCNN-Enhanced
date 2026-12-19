# Current Optimization Changes

This document records the local RTX 5070 Ti optimization work. Timing and throughput values are exploratory measurements reported during development. They have not been independently reproduced in this snapshot and do not establish numerical equivalence with the legacy CUDA backend.

## Added

- BF16 automatic mixed precision with `--amp`.
- Optional channels-last execution with `--channels-last`.
- Optional `torch.compile` with:
  - `default`
  - `reduce-overhead`
  - `max-autotune`
- Global RNG seeding.
- Optional polar-transform cache.
- CUDA placement checks for model parameters and buffers.

## Changed

The model setup order is now:

```text
model creation
    ↓
CUDA transfer
    ↓
channels-last conversion
    ↓
device verification
    ↓
torch.compile
    ↓
optimizer creation
    ↓
training
```

Training, validation and testing now consistently respect the selected memory format.

## Fixed

- Removed accidental `torch.compile` invocation from the training batch loop.
- Removed duplicate compilation.
- Fixed BatchNorm CPU/CUDA device mismatch during compilation.
- Fixed `cuda` versus `cuda:0` device validation.
- Restored actual channels-last input handling in training.

## Performance results

Test configuration:

```text
GPU: NVIDIA GeForce RTX 5070 Ti 16 GB
Model: CyResNet56
Dataset: CIFAR-100
Polar transform: LinearPolar
Backend: torch
```

| Configuration | Epoch time |
|---|---:|
| FP32, batch 512 | ~10.84 s |
| BF16, batch 512 | ~9.81 s |
| BF16 + channels_last, batch 512 | ~9.40 s |
| BF16 + channels_last + compile, batch 512 | ~2.78 s steady-state |
| BF16 + channels_last + compile, batch 384 | **~2.68 s steady-state** |

The optimized steady-state path is approximately 4× faster than the initial PyTorch FP32 path.

Current best measured throughput:

```text
~16.7k training images/s
```

at batch size 384.

## Batch-size sweep

| Batch size | Epoch time |
|---:|---:|
| 256 | ~2.98 s |
| 384 | **~2.68 s** |
| 512 | ~2.78 s |
| 768 | ~2.89 s |
| 1024 | ~3.03 s |
| 1536 | ~3.38 s |

## Compilation overhead

The first compiled epoch can take approximately two minutes because TorchInductor must compile and tune the execution graphs.

For this reason:

- use compilation for long training runs;
- disable compilation for short smoke tests;
- exclude compilation/warm-up epochs from performance comparisons.

## Polar-cache result

For CIFAR-100 32×32, the polar cache did not improve epoch time.

The feature remains useful infrastructure for future larger-resolution workloads.

## Current recommended performance configuration

```bash
--cyconv-backend torch \
--batch-size 384 \
--amp \
--channels-last \
--compile \
--compile-mode reduce-overhead
```

## Remaining validation work

The covered numerical layer tests passed in V1.3/V1.4. The earlier exploratory timings do not demonstrate end-to-end equivalence or justify replacing the default backend. See [the V2 release evidence](v2-release.md).

Required comparisons include:

- forward outputs;
- input gradients;
- weight gradients;
- multiple kernel sizes;
- stride variations;
- padding variations;
- cylindrical boundary behavior.

Until this validation is complete, the backend should remain marked as experimental.
