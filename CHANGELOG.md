# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- Added BF16 automatic mixed precision for the PyTorch CyConv2d backend.
- Added optional `channels_last` memory format.
- Added optional `torch.compile` support.
- Added compile modes: `default`, `reduce-overhead`, and `max-autotune`.
- Added deterministic global seeding for Python, NumPy, PyTorch and CUDA.
- Added optional deterministic polar-transform caching for CIFAR datasets.
- Added configurable polar-cache workers and cache batch size.
- Added CUDA parameter and buffer placement validation before compilation.

### Changed

- Changed model initialization order to move parameters and buffers to CUDA before compilation.
- Updated the PyTorch CyConv2d execution path to support BF16 and channels-last tensors.
- Updated training, validation and testing to use the selected memory format consistently.
- Added safeguards preventing cached polar preprocessing from changing augmentation semantics.

### Fixed

- Fixed repeated `torch.compile` calls inside the training batch loop.
- Fixed duplicate model compilation.
- Fixed BatchNorm CPU/CUDA device mismatch during TorchDynamo tracing.
- Fixed CUDA device validation for `cuda` versus `cuda:0`.
- Fixed channels-last handling in the training path.

### Performance

- Reduced CyResNet56 CIFAR-100 epoch time from approximately 10.84 s in the initial PyTorch FP32 configuration to approximately 2.68 s steady-state using BF16, channels-last and `torch.compile`.
- Reduced peak VRAM usage substantially through BF16 execution.
- Identified batch size 384 as the current best-throughput configuration for CyResNet56/CIFAR-100 on RTX 5070 Ti.
- Measured approximately 16.7k training images/s at the current steady-state optimum.
- Determined that polar-transform caching does not improve the current CIFAR-100 32×32 workload.
- Determined that batch sizes above the throughput optimum increase memory usage while reducing throughput.

### Known limitations

- The PyTorch CyConv2d backend still requires formal numerical equivalence testing against the legacy CUDA implementation.
- `torch.compile` introduces substantial cold-start compilation overhead.
- Performance measurements are hardware- and workload-specific.
