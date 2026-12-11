import math

import numpy as np
import pytest

from llm_calibration.conformal import (
    SCORE_FUNCTIONS,
    aps_scores,
    conformal_quantile,
    coverage,
    coverage_theory,
    lac_scores,
    prediction_sets,
    set_sizes,
    split_conformal,
)
from llm_calibration.metrics import softmax
from llm_calibration.synthetic import sample_logits_and_labels

# --- Score functions on a hand-worked example -----------------------------------


def test_scores_hand_example():
    p = np.array([[0.5, 0.3, 0.15, 0.05]])
    np.testing.assert_allclose(lac_scores(p), [[0.5, 0.7, 0.85, 0.95]])
    # APS: cumulative mass of options at least as likely as each one.
    np.testing.assert_allclose(aps_scores(p), [[0.5, 0.8, 0.95, 1.0]])


def test_aps_last_option_scores_exactly_one():
    # Rows whose float sum is not exactly 1: the least likely option must still
    # score exactly 1.0, so ties at q-hat = 1 are resolved by the rule, not rounding.
    rng = np.random.default_rng(0)
    p = softmax(rng.normal(size=(20000, 4)) * 2)
    assert not np.all(p.sum(1) == 1.0)  # rounding really does occur
    s = aps_scores(p)
    assert np.all(s.max(axis=1) == 1.0)
    # If q-hat is exactly 1, every set is the full set.
    assert prediction_sets(p, 1.0, "aps").all()


@pytest.mark.parametrize("qhat", [0.2, 0.5, 0.7, 0.8, 0.95])
def test_lac_singleton_iff_top_clears_and_runner_up_does_not(qhat):
    # LAC includes option k iff p_k >= 1 - qhat, so the set is a single answer
    # exactly when p_top >= tau > p_second (tau = 1 - qhat). This is the rule the
    # selective-prediction experiment relies on.
    p = softmax(np.random.default_rng(1).normal(size=(5000, 4)) * 2)
    tau = 1 - qhat
    srt = np.sort(p, axis=1)
    single = prediction_sets(p, qhat, "lac").sum(1) == 1
    assert np.array_equal(single, (srt[:, -1] >= tau) & (srt[:, -2] < tau))


def test_quantile_finite_sample_correction():
    scores = np.arange(1, 11) / 10  # 0.1, ..., 1.0 (n = 10)
    # alpha=0.1: k = ceil(11 * 0.9) = 10 -> 10th smallest = 1.0
    assert conformal_quantile(scores, 0.1) == pytest.approx(1.0)
    # alpha=0.2: k = ceil(11 * 0.8) = 9 -> 0.9
    assert conformal_quantile(scores, 0.2) == pytest.approx(0.9)


def test_too_few_calibration_points_gives_full_sets():
    # n = 5, alpha = 0.1: k = ceil(6 * 0.9) = 6 > 5, so no finite threshold works.
    qhat = conformal_quantile(np.linspace(0.1, 0.5, 5), 0.1)
    assert math.isinf(qhat)
    sets = prediction_sets(np.full((3, 4), 0.25), qhat)
    assert sets.all()


def test_lower_alpha_gives_larger_sets():
    logits, labels = sample_logits_and_labels(4000, rng=np.random.default_rng(5))
    probs = softmax(logits)
    sizes = [
        split_conformal(probs[:2000], labels[:2000], probs[2000:], labels[2000:], a).mean_set_size
        for a in (0.2, 0.1, 0.05)
    ]
    assert sizes[0] <= sizes[1] <= sizes[2]


# --- Coverage ≥ target on synthetic i.i.d. data ---------------------------------


@pytest.mark.parametrize("score", ["lac", "aps"])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
@pytest.mark.parametrize("model_temperature", [1.0, 3.0])
def test_coverage_guarantee_on_iid_data(score, alpha, model_temperature):
    """Average coverage over many calibration/test draws matches theory.

    For continuous scores, the expected coverage is exactly k / (n+1) with
    k = ceil((n+1)(1-alpha)), which lies in [1-alpha, 1-alpha + 1/(n+1)].
    We check it for a calibrated model AND a badly overconfident one
    (model_temperature=3 sharpens the probabilities): conformal coverage must
    not depend on the model being calibrated.
    """
    rng = np.random.default_rng(42)
    n_cal, n_test, n_trials = 500, 2000, 400
    covs = []
    for _ in range(n_trials):
        logits, labels = sample_logits_and_labels(n_cal + n_test, rng=rng)
        probs = softmax(logits * model_temperature)
        res = split_conformal(
            probs[:n_cal], labels[:n_cal], probs[n_cal:], labels[n_cal:], alpha, score
        )
        covs.append(res.coverage)
    mean_cov = float(np.mean(covs))

    k = math.ceil((n_cal + 1) * (1 - alpha))
    expected = k / (n_cal + 1)
    mc_error = np.std(covs) / np.sqrt(n_trials)
    # The guarantee itself:
    assert mean_cov >= 1 - alpha - 4 * mc_error
    # ...and it is tight (not just trivially over-covering):
    assert mean_cov == pytest.approx(expected, abs=4 * mc_error + 1e-3)


@pytest.mark.parametrize("score", ["lac", "aps"])
def test_coverage_spread_matches_theory(score):
    """Split-to-split std of coverage matches Beta + binomial theory."""
    rng = np.random.default_rng(11)
    n_cal, n_test, alpha, n_trials = 500, 2000, 0.1, 400
    covs = []
    for _ in range(n_trials):
        logits, labels = sample_logits_and_labels(n_cal + n_test, rng=rng)
        probs = softmax(logits)
        res = split_conformal(
            probs[:n_cal], labels[:n_cal], probs[n_cal:], labels[n_cal:], alpha, score
        )
        covs.append(res.coverage)
    mean, std = coverage_theory(n_cal, n_test, alpha)
    assert np.mean(covs) == pytest.approx(mean, abs=0.003)
    # Relative sampling error of a std from 400 draws is ~3.5%; allow 15%.
    assert np.std(covs, ddof=1) == pytest.approx(std, rel=0.15)


def test_coverage_theory_values():
    mean, std = coverage_theory(4213, 7021, 0.1)
    assert mean == pytest.approx(math.ceil(4214 * 0.9) / 4214)
    assert 0.004 < std < 0.008
    assert coverage_theory(5, 100, 0.1) == (1.0, 0.0)


def test_overconfident_model_still_covers_but_with_different_sets():
    """Miscalibration changes set sizes, not the coverage guarantee."""
    rng = np.random.default_rng(7)
    logits, labels = sample_logits_and_labels(20_000, rng=rng)
    for t in (1.0, 3.0):
        probs = softmax(logits * t)
        res = split_conformal(probs[:10_000], labels[:10_000], probs[10_000:], labels[10_000:], 0.1)
        assert res.coverage >= 0.89


def test_coverage_and_set_size_helpers():
    sets = np.array([[True, False, False, False], [True, True, False, False]])
    assert coverage(sets, np.array([0, 2])) == 0.5
    np.testing.assert_array_equal(set_sizes(sets), [1, 2])


def test_score_registry():
    assert set(SCORE_FUNCTIONS) == {"lac", "aps"}
