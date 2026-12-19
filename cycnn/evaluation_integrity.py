"""Checks shared by standalone evaluation and scenario launchers."""
import re
from pathlib import Path

import numpy as np


def checked_confusion_matrix(labels, predictions, num_classes, *, total, correct):
    """Keep the complete model class space, including absent classes."""
    actual = np.asarray(labels)
    predicted = np.asarray(predictions)
    if num_classes <= 0 or actual.ndim != 1 or predicted.shape != actual.shape:
        raise ValueError("Invalid class count or label/prediction shapes")
    if actual.size == 0:
        raise ValueError("Cannot evaluate an empty test set")
    for values in (actual, predicted):
        if values.dtype.kind not in "iu":
            raise ValueError("Class indices must be integers")
        if np.any(values < 0) or np.any(values >= num_classes):
            raise ValueError("Class index outside model output space")
    matrix = np.bincount(
        actual.astype(np.int64) * num_classes + predicted.astype(np.int64),
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    validate_matrix(matrix, num_classes, total=total, correct=correct)
    return matrix


def validate_matrix(matrix, num_classes, *, total, correct):
    """Reject incomplete or inconsistent confusion counts."""
    if not isinstance(matrix, np.ndarray) or matrix.shape != (num_classes, num_classes):
        raise ValueError("Confusion matrix does not cover the model class space")
    if matrix.dtype.kind not in "iu" or np.any(matrix < 0):
        raise ValueError("Confusion matrix must contain nonnegative integer counts")
    # Python integers avoid overflow while checking independently reported counts.
    observed_total = sum(map(int, matrix.flat))
    observed_correct = sum(map(int, matrix.diagonal()))
    if total <= 0 or observed_total != total or observed_correct != correct:
        raise ValueError("Confusion matrix disagrees with reported test counts")


def validate_test_artifact(log_file, matrix_file, num_classes):
    """Require one reported test count and check it against the saved NPY."""
    log = Path(log_file).read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"^Test loss:.*?Accuracy:\s*(\d+)/(\d+)\s*\(", log, re.M)
    if len(matches) != 1:
        raise ValueError("Expected exactly one completed test count in log")
    correct, total = map(int, matches[0])
    matrix = np.load(matrix_file, allow_pickle=False)
    validate_matrix(matrix, num_classes, total=total, correct=correct)
