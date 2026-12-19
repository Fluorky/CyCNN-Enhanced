# Backend and cache validation candidate

This change builds on the experiment-integrity patch. It neither changes the
default backend nor selects a new backend for historical results.

## Legacy CUDA workspace

The native extension uses float32 Winograd tiles with separately aligned
input, filter and output regions. Backpropagation adds the flipped filter
and uses a separate weight-gradient layout. The Python wrapper now computes
a capacity covering these layouts and retains the original 4 GiB upper
limit, allocating a reusable power-of-two buffer as required rather than
always reserving 4 GiB. Old allocations may remain live while an autograd
graph references them. This is not a GPU peak-memory benchmark.

For the legacy Winograd path, square inputs and padding 1 are required:
the native code assumes them. The typical kernel path does not use the tile
buffer. The wrapper rejects unsupported dtype, non-contiguous tensors,
non-default streams and inactive devices. It leaves Winograd, generic
forward and generic filter-gradient kernel arithmetic unchanged. The guards cover calls through the Python module, not direct
native-extension calls. Concurrent legacy executions are not validated.

## Cache

CIFAR-only deterministic preprocessing is unchanged. Version-2 filenames
keep existing version-1 caches intact. Identities include raw image and label
content, order, normalization, transform mode, implementation and dependency
versions. Loaded tensors must have the expected shape, dtype, labels, finite
values and matching digest. A stale or invalid cache requires
`--rebuild-polar-cache`. Rebuilding writes a unique sibling temporary file
and replaces the previous cache only after serialization succeeds. Use
only trusted local cache files; tensor-only loading is not a security sandbox.

## Validation

From the repository's `cycnn/` directory, in an environment with PyTorch,
torchvision, NumPy, OpenCV, pytest and the compiled legacy extension:

```bash
python -m unittest discover -s tests -p test_backend_cache_contracts.py -v
python -m unittest discover -s tests -p test_experiment_integrity.py -v
python -m pytest -q -rs tests/test_polar_cache.py tests/test_cyconv_backends.py
CYCNN_REQUIRE_CUDA=1 python -m pytest -q -rs tests/test_cyconv_backends.py
```

The last command requires CUDA and the extension, rather than silently
skipping their comparison. FP32 uses TF32-disabled forward and backward
comparisons with explicitly shared upstream gradients. BF16 is a separate
approximate test, not a claim of bitwise identity. The CPU oracle implements
angular wrap and zero radial padding independently of the PyTorch module.
If any gate fails, preserve the current release and investigate before
selecting the torch backend for historical experiments. Full model training,
historical benchmark reproduction and performance measurement are separate
gates.

## Generic CUDA input-gradient correction

The V1.3 GPU validation exposed an existing generic backward-data defect at
stride 2, padding 1 (53 of 54 tests passed before the correction). The forward
kernel samples input row `(output_row * stride + filter_row * dilation -
padding) % input_height`. The old backward-data kernel instead divided
before adding padding and wrapped in output coordinates. The corrected
kernel finds every valid output-coordinate preimage, and uses the nonwrapped
inverse relation on the zero-padded radial axis.

The existing strict randomized test is retained. The candidate adds seven
small-integer, exact forward and input/filter-gradient comparisons against
an independent scatter reference, including odd angular sizes and repeated
preimages. No tolerance was relaxed. Rebuild the extension before running
the GPU gate. The complete V1.3 suite passed 61/61 on the supplied WSL GPU run; V1.4 passed 71/71.

This is a training-correctness change: older legacy-trained models using
affected layers may have different optimization trajectories than corrected
models. Existing checkpoints and historical inference/analysis artifacts
are unchanged; do not describe corrected training as an identical
reproduction of those historical runs.
