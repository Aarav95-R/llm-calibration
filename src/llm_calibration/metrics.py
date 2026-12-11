"""Calibration metrics and temperature scaling.

Conventions used throughout the package:

* ``logits``: float array of shape ``(n, K)`` — raw scores for the K answer options
  (K = 4 for MMLU: A/B/C/D).
* ``probs``: float array of shape ``(n, K)`` whose rows sum to 1.
* ``labels``: int array of shape ``(n,)`` with the index of the correct option.

Plain-language summary
----------------------
A model is *calibrated* if, among all questions where it says "I'm 70% sure",
it is right about 70% of the time. The metrics here measure how far a model is
from that ideal:

* **ECE** (expected calibration error) groups predictions by confidence and
  averages the gap between confidence and accuracy in each group.
* **Brier score** is the mean squared error between the predicted probability
  vector and the one-hot truth. It rewards both calibration and being right.
* **NLL** (negative log-likelihood) is the average surprise, ``-log p(true)``.
  It punishes confident mistakes very heavily.

Brier and NLL are *proper scoring rules*: in expectation, they are minimised by
reporting your true beliefs, so they can't be gamed. ECE is not proper (a model
that always predicts the base rate has ECE ≈ 0 but is useless), which is why we
report all three.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from scipy.special import softmax as _softmax

BinStrategy = Literal["uniform", "quantile"]


def softmax(logits: ArrayLike, temperature: float = 1.0) -> NDArray[np.float64]:
    """Convert logits to probabilities, optionally dividing by a temperature first.

    ``T > 1`` flattens the distribution (less confident), ``T < 1`` sharpens it.
    Dividing by T never changes which option has the highest score, so accuracy
    is unaffected by temperature.
    """
    z = np.asarray(logits, dtype=np.float64)
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    return _softmax(z / temperature, axis=-1)


def _check(probs: ArrayLike, labels: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2-D (n, K), got shape {p.shape}")
    if y.shape != (p.shape[0],):
        raise ValueError(f"labels must have shape ({p.shape[0]},), got {y.shape}")
    if y.min() < 0 or y.max() >= p.shape[1]:
        raise ValueError("labels out of range")
    return p, y


def accuracy(probs: ArrayLike, labels: ArrayLike) -> float:
    """Fraction of rows whose highest-probability option is the correct one."""
    p, y = _check(probs, labels)
    return float(np.mean(p.argmax(axis=1) == y))


@dataclass(frozen=True)
class ReliabilityBins:
    """Per-bin statistics behind ECE and the reliability diagram.

    Attributes:
        counts: number of predictions in each bin.
        mean_confidence: average top-1 confidence in each bin (NaN if empty).
        accuracy: fraction correct in each bin (NaN if empty).
        lower, upper: confidence range covered by each bin.
    """

    counts: NDArray[np.int64]
    mean_confidence: NDArray[np.float64]
    accuracy: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]


def reliability_bins(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
    strategy: BinStrategy = "uniform",
) -> ReliabilityBins:
    """Group predictions by top-1 confidence and compute accuracy per group.

    Args:
        probs: predicted probabilities, shape ``(n, K)``.
        labels: correct option indices, shape ``(n,)``.
        n_bins: number of bins.
        strategy: ``"uniform"`` splits [0, 1] into equal-width bins (the classic
            ECE). ``"quantile"`` makes bins with (almost) equal numbers of
            predictions ("equal-mass"), so no bin is nearly empty. LLMs pile most
            predictions into a few high-confidence bins, where equal-width bins
            would leave the rest empty or noisy.
    """
    p, y = _check(probs, labels)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    n = conf.shape[0]

    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        # Bin i holds (edges[i], edges[i+1]]; confidence 1.0 goes in the last bin.
        idx = np.clip(np.ceil(conf * n_bins).astype(np.int64) - 1, 0, n_bins - 1)
        groups = [np.flatnonzero(idx == b) for b in range(n_bins)]
        lower, upper = edges[:-1], edges[1:]
    elif strategy == "quantile":
        order = np.argsort(conf, kind="stable")
        groups = np.array_split(order, n_bins)
        lower = np.array([conf[g].min() if g.size else np.nan for g in groups])
        upper = np.array([conf[g].max() if g.size else np.nan for g in groups])
    else:
        raise ValueError(f"unknown strategy {strategy!r}")

    counts = np.array([g.size for g in groups], dtype=np.int64)
    mean_conf = np.array([conf[g].mean() if g.size else np.nan for g in groups])
    acc = np.array([correct[g].mean() if g.size else np.nan for g in groups])
    assert counts.sum() == n
    return ReliabilityBins(counts, mean_conf, acc, np.asarray(lower), np.asarray(upper))


def expected_calibration_error(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
    strategy: BinStrategy = "uniform",
) -> float:
    """Expected calibration error of the top-1 prediction.

    ``ECE = Σ_b (n_b / n) · |accuracy_b − confidence_b|`` — the confidence/accuracy
    gap in each bin, weighted by how many predictions fall in it. 0 is perfect.

    Note: with finite data ECE is biased *upwards* (random noise in each bin's
    accuracy never cancels because of the absolute value), so a perfectly
    calibrated model still scores slightly above 0, roughly ``O(sqrt(n_bins / n))``.
    """
    bins = reliability_bins(probs, labels, n_bins=n_bins, strategy=strategy)
    mask = bins.counts > 0
    weights = bins.counts[mask] / bins.counts.sum()
    gaps = np.abs(bins.accuracy[mask] - bins.mean_confidence[mask])
    return float(np.sum(weights * gaps))


def ece_noise_floor(
    probs: ArrayLike,
    n_bins: int = 15,
    rng: np.random.Generator | None = None,
    n_draws: int = 1,
) -> float:
    """ECE these exact probabilities would get if they were *perfectly* calibrated.

    Draw a fake correct answer for each question from the model's own
    probabilities, so the predictions are calibrated by construction, and compute
    ECE against those. The result is pure finite-sample noise (ECE is biased
    upwards): roughly the smallest ECE we could expect on this many questions.
    An observed ECE close to this floor is indistinguishable from perfect calibration.
    """
    p = np.asarray(probs, dtype=np.float64)
    rng = np.random.default_rng() if rng is None else rng
    cdf = np.cumsum(p, axis=1)
    vals = []
    for _ in range(n_draws):
        u = rng.random(p.shape[0])
        fake = np.minimum((cdf < u[:, None]).sum(axis=1), p.shape[1] - 1)
        vals.append(expected_calibration_error(p, fake, n_bins))
    return float(np.mean(vals))


def brier_score(probs: ArrayLike, labels: ArrayLike) -> float:
    """Multi-class Brier score: mean over rows of ``Σ_k (p_k − 1[k = y])²``.

    Ranges from 0 (certain and right) to 2 (certain and wrong). Uniform guessing
    over 4 options scores 0.75.
    """
    p, y = _check(probs, labels)
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def negative_log_likelihood(probs: ArrayLike, labels: ArrayLike, eps: float = 1e-12) -> float:
    """Mean ``−log p(true option)``. Uniform guessing over 4 options scores log 4 ≈ 1.386."""
    p, y = _check(probs, labels)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], eps, 1.0))))


def nll_from_logits(logits: ArrayLike, labels: ArrayLike, temperature: float = 1.0) -> float:
    """NLL computed directly from logits (numerically stable via log-softmax)."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    logp = log_softmax(z / temperature, axis=1)
    return float(-np.mean(logp[np.arange(len(y)), y]))


def fit_temperature(
    logits: ArrayLike,
    labels: ArrayLike,
    bounds: tuple[float, float] = (0.05, 20.0),
) -> float:
    """Find the temperature T that minimises NLL of ``softmax(logits / T)``.

    Temperature scaling is a one-parameter fix: divide every logit by the same T.
    T > 1 means the model was over-confident, T < 1 under-confident. Because it
    can't change the ranking of options, accuracy is unchanged — only confidence.

    We search over ``log T`` (so 0.5 and 2 are equally far from 1) with bounded
    Brent's method. That is safe because NLL as a function of ``1/T`` is convex,
    so it has a single minimum and the 1-D search can't get stuck in a wrong one.

    Fit this on a calibration split, never on the test split.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    res = minimize_scalar(
        lambda log_t: nll_from_logits(z, y, float(np.exp(log_t))),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-6},
    )
    t = float(np.exp(res.x))
    if np.isclose(res.x, lo, atol=1e-3) or np.isclose(res.x, hi, atol=1e-3):
        raise RuntimeError(f"fitted temperature {t:.4f} hit the search bound {bounds}")
    return t


def calibration_summary(probs: ArrayLike, labels: ArrayLike, n_bins: int = 15) -> dict[str, float]:
    """All headline metrics in one dict (used to build the results tables)."""
    return {
        "accuracy": accuracy(probs, labels),
        "ece": expected_calibration_error(probs, labels, n_bins, "uniform"),
        "ece_equal_mass": expected_calibration_error(probs, labels, n_bins, "quantile"),
        "brier": brier_score(probs, labels),
        "nll": negative_log_likelihood(probs, labels),
    }
