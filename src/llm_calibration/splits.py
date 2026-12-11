"""Random three-way splits of the question pool, one per seed.

Every analysis phase uses the *same* splits, so a question used to fit the
temperature is never used to calibrate conformal sets or to measure results:

* ``fit_t``: fit the temperature-scaling parameter T (Phase 4).
* ``cal``: calibrate conformal prediction sets (Phase 5).
* ``test``: report every metric.

Why plain random (not stratified by subject)? Split conformal's coverage
guarantee needs the calibration and test questions to be *exchangeable* — drawn
the same way from the same pool. A uniformly random permutation gives exactly
that. Repeating over many seeds shows how much the results move just because of
which questions happened to land in which part.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

SplitName = Literal["fit_t", "cal", "test"]
SPLIT_NAMES: tuple[SplitName, ...] = ("fit_t", "cal", "test")
DEFAULT_FRACTIONS: tuple[float, float, float] = (0.2, 0.3, 0.5)


def three_way_split(
    n: int,
    seed: int,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
) -> dict[SplitName, NDArray[np.int64]]:
    """Randomly partition row indices ``0..n-1`` into fit_t / cal / test.

    Args:
        n: number of rows (questions) in the pool.
        seed: seed for ``numpy.random.default_rng``; the same seed always gives
            the same split.
        fractions: shares of the pool for (fit_t, cal, test); must sum to 1.

    Returns:
        Dict mapping split name to a sorted array of row indices. The three
        arrays are disjoint and together cover every row exactly once.
    """
    if len(fractions) != 3 or any(f <= 0 for f in fractions):
        raise ValueError(f"need three positive fractions, got {fractions}")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1, got {sum(fractions)}")
    perm = np.random.default_rng(seed).permutation(n)
    n_fit = int(round(fractions[0] * n))
    n_cal = int(round(fractions[1] * n))
    parts = np.split(perm, [n_fit, n_fit + n_cal])
    return {
        name: np.sort(part).astype(np.int64) for name, part in zip(SPLIT_NAMES, parts, strict=True)
    }
