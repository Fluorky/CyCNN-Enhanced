# CyCNN-Enhanced 2.0.0 release candidate

## Completed historical validation (V1.4)

The supplied WSL Docker run on the reported RTX 5070 Ti setup used NVIDIA
NGC PyTorch 25.02 (PyTorch 2.7.0a0+ecf3bae). V1.3 passed 61 tests; V1.4
passed 71 tests in 16.54 seconds. All 48 isolated benchmark processes
passed, with matching paired input and model-state hashes
(`complete=True`). The GPU image ID reported for V1.4 is
`sha256:f3ec8ba6036bf25a7912e5841fff033887d07e2535b48bc8f0996a98dda5e90e`.
This evidence relates to the V1.4 image, not the as-yet unvalidated RC.

## Synthetic training-step measurements

Each configuration had two independent repeats, three warmup and eight
measured steps per repeat. Timing excludes data movement, dataset
preprocessing, epoch-level validation and compilation. See
[benchmark protocol](backend-benchmark.md). The median of per-repeat
medians is shown in milliseconds; memory is the maximum measured PyTorch
allocator allocation in MiB across repeats.

| Model | Batch | Legacy FP32 time / MiB | Torch FP32 time / MiB | Torch BF16 time / MiB | Torch BF16 + CL time / MiB |
|---|---:|---:|---:|---:|---:|
| CyResNet-56 | 64 | 40.24 / 347.8 | 74.14 / 486.6 | 71.50 / 268.9 | 61.15 / 268.8 |
| CyResNet-56 | 128 | 73.73 / 641.1 | 71.26 / 923.9 | 74.16 / 489.7 | 56.63 / 488.2 |
| CyResNet-110 | 64 | 105.03 / 606.7 | 145.65 / 909.3 | 104.81 / 488.2 | 138.08 / 480.1 |
| CyResNet-110 | 128 | 124.01 / 1152.0 | 131.38 / 1766.1 | 121.35 / 912.9 | 122.57 / 911.3 |
| CyVGG-19 | 64 | 13.59 / 529.9 | 23.32 / 526.0 | 20.68 / 384.4 | 33.54 / 384.2 |
| CyVGG-19 | 128 | 20.83 / 814.2 | 30.66 / 789.8 | 28.66 / 521.6 | 21.86 / 520.0 |

The corrected default legacy backend remains competitive. The strongest
observed alternative speedup was 1.30x for CyResNet-56 at batch 128
(BF16/CL), with approximately 24% less allocated memory. For CyVGG-19 at
batch 128 BF16/CL used approximately 36% less allocated memory, but was
about 5% slower than legacy in this short run. Differences near 0--2%
should not be interpreted as robust improvements. The legacy workspace
observed ranged from 32 to 256 MiB in these configurations (not total
memory and not a universal bound). No performance threshold gates release.

## RC1 release gate (pending)

From the repository root:

```bash
docker build -f Dockerfile.light -t cycnn:gpu-light-v2rc1 .
docker run --rm --gpus all --shm-size=8g -e CYCNN_REQUIRE_CUDA=1 \
  cycnn:gpu-light-v2rc1 python -m pytest -q -rs tests/
docker run --rm cycnn:gpu-light-v2rc1 python main.py --version
```

Expected: 75 passed, version `2.0.0rc1`. The new four cases use temporary,
synthetic MNIST-shaped IDX files, one epoch, a checkpoint reloaded by a
fresh CLI subprocess, and a 10-class confusion matrix and PNG. They do
not require downloads or alter any user's datasets or checkpoints.
Run the GPU gate with BF16-capable hardware; missing CUDA or BF16 is a
failure when `CYCNN_REQUIRE_CUDA=1`. The separate CPU smoke case forces
CUDA invisible while using the GPU image's Python dependencies; it does
not certify the standalone CPU Docker image. GitHub CI remains a CPU-only
contract check, not a substitute for this GPU gate.

Record the commit, image ID, test output and V1.4 benchmark evidence
before creating the annotated RC tag. Do not tag stable until the
release gate passes and the stable version metadata is finalized.

## Scientific scope and migration

- The corrected generic CUDA backward-data kernel changes affected legacy
  training trajectories, including stride-two convolutions. Preserve
  previously trained checkpoints and report their historical software
  revision. Inference kernels were not modified by the gradient fix.
- Do not claim that retraining with the corrected kernel reproduces
  historical accuracies or timings bit-for-bit. The historical evaluation
  artifacts are separate from newly trained models.
- The default legacy FP32 selection is intentionally unchanged. The
  alternative PyTorch backend supports BF16 and channels-last, but
  complete accuracy/retraining comparisons, other GPUs and untested
  geometries are not certified by the synthetic benchmark.
- V2 cache files have a distinct versioned name and source/content
  identity. Existing V1 cache files are preserved.
- No PyPI publication, training datasets, private paths or model weights
  are required for this source release.
