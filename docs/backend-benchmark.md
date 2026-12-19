# Synthetic CUDA backend benchmark (V1.4)

This benchmark is additive and requires the corrected V1.3 CUDA extension.
It does not select a default backend, change training code, read any
research dataset, or modify historical checkpoints and publication artifacts.

## Workload

The models are CyResNet-56, CyResNet-110 and CyVGG-19, configured as for
CIFAR-100. Each worker builds a new model and repeatedly processes a seeded,
GPU-resident synthetic batch (3 x 32 x 32, 100 classes). The step covers
zeroing gradients, model forward, cross-entropy, backward and the SGD
update (learning rate 0.001, momentum 0.9, weight decay 1e-5).
The input and initial model state are hashed before transfer to CUDA.
Each paired repeat uses the same seed across all four modes. This checks
common initial conditions, not identical training trajectories or accuracy.
Dropout, reduced precision and GPU arithmetic may still differ.

The configurations are legacy FP32, torch FP32, torch BF16 and torch BF16
with channels-last. TF32 and cuDNN automatic benchmark selection are disabled
for controlled comparison. The script does not use torch.compile. Each
case/repeat runs in a fresh GPU process and the order is reproducibly
shuffled. No other GPU jobs should run during the benchmark.

## Outputs and measurement

From the repository root, build the GPU image (including the V1.3 CUDA fix):

```bash
docker build -f Dockerfile.light -t cycnn:gpu-light-v14 .
mkdir -p "$PWD/cycnn/benchmarks"
docker run --rm --gpus all --shm-size=8g \
  -v "$PWD/cycnn/benchmarks:/app/cycnn/benchmarks" \
  cycnn:gpu-light-v14 \
  python benchmark_backends.py --batches 64 128 --warmup 3 --steps 8 \
    --repeats 2 --out benchmarks/backend-v14
```

This plans 48 fresh processes (3 models, 2 batch sizes, 4 modes, 2 repeats).
For a shorter smoke run use `--models cyresnet56 --batches 32 --warmup 2
--steps 3 --repeats 1 --out benchmarks/backend-smoke`.
For a stronger measurement use at least 3 repeats and 20 timed steps.
Use a fresh output directory per invocation; overwriting is refused.

The timer synchronizes CUDA around each measured step. CUDA-event times
are also retained for diagnostics. Per-run medians and p95 use raw
samples; aggregate medians are medians of repeated run medians. Group
memory is the maximum of measured allocator peaks across repeats. Warmup
peaks and the final legacy workspace size are separately recorded.
Reserved/allocated memory are PyTorch CUDA allocator measurements, not
whole-device memory use. For example, external library allocations,
drivers and other processes may not be included. Warmup costs, initial
model preparation, data loading and polar transformation are outside
timed steps. Do not equate synthetic throughput with full training speed
or use synthetic losses as accuracy evidence.

Each case writes a log and a JSON record. The summary contains pass/failed
counts, median/p95 timing, samples per second, measured allocator peaks
and speedup (ratio of legacy median over candidate median). Incomplete
groups are never assigned speedups. Cross-mode input/model digest
mismatches suppress the corresponding speedups and fail the run.
The benchmark exits nonzero for failures, CUDA OOMs, timeouts, missing
results, unsupported modes or digest mismatches, while preserving evidence.
A smaller batch or a supported mode can be benchmarked separately. No
speedup is a release requirement; only correct and complete measurement.

## Release evidence

Keep `plan.json`, `runs.json`, `summary.json`, `summary.csv`, hardware
snapshot and case logs together. Record the exact Git commit and Docker
image ID alongside them. The 61 V1.3 tests passed on the supplied WSL GPU
run. The V1.4 planning/reporting contracts can be tested without PyTorch
or CUDA; actual performance remains a GPU-only validation.
