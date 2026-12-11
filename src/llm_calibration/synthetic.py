"""Synthetic data with known ground truth, used to test the maths before real data."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from llm_calibration.metrics import softmax


def sample_logits_and_labels(
    n: int,
    n_classes: int = 4,
    logit_scale: float = 2.0,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Draw "true" logits and labels sampled from ``softmax(true logits)``.

    By construction, ``softmax(true logits)`` is perfectly calibrated: each label
    really is drawn with exactly those probabilities.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    logits = rng.normal(0.0, logit_scale, size=(n, n_classes))
    probs = softmax(logits)
    # Inverse-CDF sampling of one label per row.
    u = rng.random((n, 1))
    labels = (u > np.cumsum(probs, axis=1)).sum(axis=1)
    labels = np.minimum(labels, n_classes - 1).astype(np.int64)
    return logits, labels
