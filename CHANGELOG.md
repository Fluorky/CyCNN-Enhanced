# Changelog

All notable changes to this project will be documented in this file.

## [2.0.0] - 2026-12-19

### Added

- Add four offline CLI smoke cases covering CPU torch, CUDA legacy, CUDA
  torch FP32, and CUDA torch BF16/channels-last training, checkpoint reload,
  evaluation and the full-class confusion matrix.
- Add a version flag and release validation notes with measured V1.4
  performance, supported scope and historical-training limitations.

- Add an isolated synthetic training-step CUDA benchmark for legacy FP32,
  torch FP32, torch BF16 and torch BF16 with channels-last. Persist per-step
  wall/event times, allocator peaks, paired input/model hashes, failure
  logs, and aggregate CSV/JSON evidence. This does not change model training.

- Added an experimental PyTorch implementation of cylindrical convolution alongside the legacy CUDA backend.
- Added a seeded train/validation split, seeded training-data shuffling, configurable DataLoader settings, synchronized epoch timing and peak GPU memory reporting.
- Added a scaling benchmark and an initial forward/backward backend equivalence test.
- Restored the required output directory argument for testing during training.
- Added BF16 automatic mixed precision for the PyTorch CyConv2d backend.
- Added optional `channels_last` memory format.
- Added optional `torch.compile` support.
- Added compile modes: `default`, `reduce-overhead`, and `max-autotune`.
- Added global seeding for Python, NumPy, PyTorch and CUDA.
- Added optional deterministic polar-transform caching for CIFAR datasets.
- Added configurable polar-cache workers and cache batch size.
- Added CUDA parameter and buffer placement validation before compilation.

### Changed

- Changed model initialization order to move parameters and buffers to CUDA before compilation.
- Updated the PyTorch CyConv2d execution path to support BF16 and channels-last tensors.
- Updated training, validation and testing to use the selected memory format consistently.
- Added safeguards preventing cached polar preprocessing from changing augmentation semantics.

### Fixed

- Omit the scheduler's deprecated verbosity argument without changing
  its learning-rate schedule parameters.

- Correct legacy generic CUDA input gradients when stride and padding
  interact. Invert angular wrap in input coordinates and sum every valid
  output-row contribution; leave forward and weight-gradient kernels
  unchanged. Historical training checkpoints are not retroactively corrected.

- Introduce version-2 polar cache identities and tensor content checks, safe
  tensor-only loading and atomic rebuilds. Preserve version-1 cache files.
- Size the legacy CUDA workspace from the native tile layout and reject
  unsupported Winograd geometry instead of risking incorrect indexing.
- Add an independent CPU convolution oracle and CUDA FP32/BF16 validation
  cases. The covered GPU cases passed in V1.4; broader equivalence is not claimed.

- Preserve the full class space when producing confusion matrices, validate
  sample totals and correct predictions, and reject empty test sets.
- Reject unsupported polar-transform names at the CLI.
- Use the active Python interpreter, checked subprocesses and completion
  records for all four scenario launchers. Preserve partial and replaced
  artifacts in a recovery directory.
- Save the first validation checkpoint even when accuracy is zero and create
  checkpoint destination directories.
- Add CPU regression tests and a Windows/Linux CI workflow for scenario
  execution and matrix integrity.


- Fixed repeated `torch.compile` calls inside the training batch loop.
- Fixed duplicate model compilation.
- Fixed BatchNorm CPU/CUDA device mismatch during TorchDynamo tracing.
- Fixed CUDA device validation for `cuda` versus `cuda:0`.
- Fixed channels-last handling in the training path.

### Performance

Local exploratory measurements from the RTX 5070 Ti optimization work, pending independent reproduction.

- Reduced CyResNet56 CIFAR-100 epoch time from approximately 10.84 s in the initial PyTorch FP32 configuration to approximately 2.68 s steady-state using BF16, channels-last and `torch.compile`.
- Reduced peak VRAM usage substantially through BF16 execution.
- Identified batch size 384 as the current best-throughput configuration for CyResNet56/CIFAR-100 on RTX 5070 Ti.
- Measured approximately 16.7k training images/s at the current steady-state optimum.
- Determined that polar-transform caching does not improve the current CIFAR-100 32×32 workload.
- Determined that batch sizes above the throughput optimum increase memory usage while reducing throughput.

### Known limitations

- Launcher resume checks and failure propagation still require hardening.
- The current seeded split does not group different rotated copies of a source image.
- The legacy backend retains its fixed 4 GiB workspace.

- The PyTorch CyConv2d backend still requires formal numerical equivalence testing against the legacy CUDA implementation.
- `torch.compile` introduces substantial cold-start compilation overhead.
- Performance measurements are hardware- and workload-specific.
