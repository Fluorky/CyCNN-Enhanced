"""Stable content identities, independent of PyTorch and OpenCV."""
import hashlib
import json

import numpy as np


def array_digest(array):
    a = np.ascontiguousarray(array)
    if a.dtype.hasobject:
        raise ValueError("Object arrays cannot be hashed")
    h = hashlib.sha256()
    h.update(json.dumps([a.dtype.str, a.shape], separators=(",", ":")).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def cache_identity(data, targets, metadata):
    raw = np.asarray(data)
    labels = np.asarray(targets)
    if raw.ndim != 4 or raw.dtype != np.uint8 or raw.shape[-1] != 3 or not len(raw):
        raise ValueError("Polar cache requires nonempty uint8 NHWC RGB source data")
    if labels.shape != (len(raw),) or labels.dtype.kind not in "iu":
        raise ValueError("Polar cache requires one integer label per image")
    if np.any(labels < 0):
        raise ValueError("Negative class label")
    h = hashlib.sha256()
    h.update(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    h.update(array_digest(raw).encode())
    h.update(array_digest(labels).encode())
    return h.hexdigest()
