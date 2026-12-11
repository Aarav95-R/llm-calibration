"""Split conformal prediction for multiple-choice classification.

Plain-language summary
----------------------
Instead of one answer, conformal prediction outputs a *set* of answers, e.g.
``{B, D}``, with a guarantee: the set contains the correct answer for at least
``1 − α`` of test questions (e.g. 90% for ``α = 0.1``).

Recipe ("split" conformal):

1. Pick a **nonconformity score** ``s(x, y)`` — how "strange" answer ``y`` looks
   for question ``x`` according to the model. High = unlikely.
2. On a held-out **calibration set** of n questions with known answers, compute
   the score of the *correct* answer for each one.
3. Take ``q̂`` = the ``⌈(n+1)(1−α)⌉ / n`` empirical quantile of those scores.
4. For a new question, include every option whose score is ``≤ q̂``.

Why it works: if calibration and test questions are *exchangeable* (roughly,
drawn the same way; any ordering of them is equally likely), the correct
answer's score on a new question is equally likely to land in any rank among the
n calibration scores. So it falls at or below the ``k``-th smallest with
probability ``k / (n+1)``. Choosing ``k = ⌈(n+1)(1−α)⌉`` makes that ≥ ``1 − α``.
The ``+1`` counts the test point itself; that is the finite-sample correction.

The guarantee is *marginal* (on average over questions and calibration draws),
holds for *any* model — even a badly calibrated one — and says nothing about
set size. A bad model gets big sets, not broken coverage. What it does need is
exchangeability, which a subject shift (calibrate on STEM, test on humanities)
breaks; that is what our distribution-shift experiment tests.

Scores implemented
------------------
* **LAC** (least ambiguous classifier): ``s(x, y) = 1 − p(y | x)``. Gives the
  smallest sets on average, but tends to under-cover hard questions and
  over-cover easy ones.
* **APS** (adaptive prediction sets): ``s(x, y)`` = total probability of all
  options at least as likely as ``y``. Sets grow when the model is unsure, giving
  more even coverage across difficulty, at the price of larger sets. We use the
  non-randomised version, which can only over-cover (the safe direction).

Both are written as a function returning scores for *every* option, shape
``(n, K)``. The calibration step reads off the column of the correct answer, and
the prediction step thresholds the whole matrix. Using the same function for
both guarantees they agree.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

ScoreName = Literal["lac", "aps"]


def lac_scores(probs: ArrayLike) -> NDArray[np.float64]:
    """LAC nonconformity score for every option: ``1 − p_k``. Shape ``(n, K)``."""
    p = np.asarray(probs, dtype=np.float64)
    return 1.0 - p


def aps_scores(probs: ArrayLike) -> NDArray[np.float64]:
    """APS (non-randomised) score for every option.

    ``s_k = Σ_j p_j · 1[p_j ≥ p_k]``: the probability mass of option k plus all
    options ranked above it. The top option's score equals its own probability;
    the least likely option's score is 1. Shape ``(n, K)``.
    """
    p = np.asarray(probs, dtype=np.float64)
    # (n, K, K) comparison is fine for K = 4.
    ge = p[:, None, :] >= p[:, :, None]  # ge[i, k, j] = p_ij >= p_ik
    cum = np.sum(p[:, None, :] * ge, axis=2)
    # Divide by the row total so the least likely option scores *exactly* 1.0
    # (x / x is exact in floating point). Without this, that score lands a few
    # ulps either side of 1 depending on rounding. When more than α of correct
    # answers are ranked last, q̂ sits on that tie, and set membership would
    # then be decided by rounding noise instead of by the tie rule.
    return cum / p.sum(axis=1, keepdims=True)


SCORE_FUNCTIONS: dict[str, Callable[[ArrayLike], NDArray[np.float64]]] = {
    "lac": lac_scores,
    "aps": aps_scores,
}


def conformal_quantile(cal_scores: ArrayLike, alpha: float) -> float:
    """Threshold ``q̂``: the ``⌈(n+1)(1−α)⌉``-th smallest calibration score.

    Returns ``inf`` when n is too small for the requested coverage (then every
    prediction set is the full set — honest, if unhelpful). E.g. for α = 0.1 you
    need n ≥ 9.
    """
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = s.shape[0]
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    return float(s[k - 1])


def prediction_sets(probs: ArrayLike, qhat: float, score: ScoreName = "lac") -> NDArray[np.bool_]:
    """Boolean mask ``(n, K)``: option k is in the set iff its score ≤ ``q̂``."""
    return SCORE_FUNCTIONS[score](probs) <= qhat


def coverage(sets: ArrayLike, labels: ArrayLike) -> float:
    """Fraction of rows whose set contains the correct option."""
    m = np.asarray(sets, dtype=bool)
    y = np.asarray(labels, dtype=np.int64)
    return float(np.mean(m[np.arange(len(y)), y]))


def set_sizes(sets: ArrayLike) -> NDArray[np.int64]:
    """Number of options in each prediction set."""
    return np.asarray(sets, dtype=bool).sum(axis=1).astype(np.int64)


def coverage_theory(n_cal: int, n_test: int, alpha: float) -> tuple[float, float]:
    """Expected test coverage and its spread across random splits (exchangeable data).

    With continuous scores, the coverage *conditional on one calibration set* is
    ``Beta(k, n+1-k)``-distributed with ``k = ⌈(n+1)(1−α)⌉`` (Vovk, 2012; Angelopoulos
    & Bates, 2021). Its mean is ``k/(n+1)`` — a hair above 1 − α. Measuring that on a
    finite test set adds binomial noise. The two variances add.

    Returns:
        ``(mean, std)`` of the empirical test coverage over random splits.
    """
    k = int(np.ceil((n_cal + 1) * (1 - alpha)))
    if k > n_cal:
        return 1.0, 0.0
    a, b = k, n_cal + 1 - k
    mean = a / (a + b)
    var_cal = a * b / ((a + b) ** 2 * (a + b + 1))
    # E[c(1-c)] / n_test, with E[c(1-c)] = mean(1-mean) - var_cal.
    var_test = (mean * (1 - mean) - var_cal) / n_test
    return float(mean), float(np.sqrt(var_cal + var_test))


@dataclass(frozen=True)
class ConformalResult:
    """Outcome of calibrating on one split and evaluating on another."""

    qhat: float
    sets: NDArray[np.bool_]
    coverage: float
    mean_set_size: float


def split_conformal(
    cal_probs: ArrayLike,
    cal_labels: ArrayLike,
    test_probs: ArrayLike,
    test_labels: ArrayLike,
    alpha: float = 0.1,
    score: ScoreName = "lac",
) -> ConformalResult:
    """Calibrate ``q̂`` on the calibration split, then build and score test sets."""
    cal_p = np.asarray(cal_probs, dtype=np.float64)
    cal_y = np.asarray(cal_labels, dtype=np.int64)
    cal_s = SCORE_FUNCTIONS[score](cal_p)[np.arange(len(cal_y)), cal_y]
    qhat = conformal_quantile(cal_s, alpha)
    sets = prediction_sets(test_probs, qhat, score)
    return ConformalResult(
        qhat=qhat,
        sets=sets,
        coverage=coverage(sets, test_labels),
        mean_set_size=float(set_sizes(sets).mean()),
    )
