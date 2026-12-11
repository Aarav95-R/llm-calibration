import numpy as np
import pytest

from llm_calibration.metrics import (
    accuracy,
    brier_score,
    calibration_summary,
    ece_noise_floor,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    nll_from_logits,
    reliability_bins,
    softmax,
)
from llm_calibration.synthetic import sample_logits_and_labels


@pytest.fixture(scope="module")
def calibrated_data():
    # Labels are drawn from softmax(logits), so these probabilities are
    # perfectly calibrated by construction.
    logits, labels = sample_logits_and_labels(200_000, rng=np.random.default_rng(1))
    return logits, labels


# --- Known values -------------------------------------------------------------


def test_uniform_guessing_reference_values():
    probs = np.full((8, 4), 0.25)
    labels = np.arange(8) % 4
    assert brier_score(probs, labels) == pytest.approx(0.75)
    assert negative_log_likelihood(probs, labels) == pytest.approx(np.log(4))


def test_perfect_confident_predictions():
    labels = np.array([0, 1, 2, 3])
    probs = np.eye(4)[labels]
    assert accuracy(probs, labels) == 1.0
    assert brier_score(probs, labels) == pytest.approx(0.0)
    assert negative_log_likelihood(probs, labels) == pytest.approx(0.0, abs=1e-9)
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)


def test_nll_from_logits_matches_probs():
    logits, labels = sample_logits_and_labels(1000, rng=np.random.default_rng(2))
    for t in (0.5, 1.0, 3.0):
        assert nll_from_logits(logits, labels, t) == pytest.approx(
            negative_log_likelihood(softmax(logits, t), labels)
        )


def test_bins_partition_all_predictions():
    logits, labels = sample_logits_and_labels(5000, rng=np.random.default_rng(3))
    probs = softmax(logits)
    for strategy in ("uniform", "quantile"):
        bins = reliability_bins(probs, labels, n_bins=15, strategy=strategy)
        assert bins.counts.sum() == 5000
    # Equal-mass bins really are (almost) equal in size.
    q = reliability_bins(probs, labels, n_bins=15, strategy="quantile")
    assert q.counts.max() - q.counts.min() <= 1


# --- ECE ≈ 0 on perfectly calibrated predictions --------------------------------


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_ece_near_zero_when_perfectly_calibrated(calibrated_data, strategy):
    logits, labels = calibrated_data
    ece = expected_calibration_error(softmax(logits), labels, n_bins=15, strategy=strategy)
    # Not exactly 0: finite-sample noise in each bin biases ECE slightly upwards.
    assert ece < 0.01


def test_ece_noise_floor_matches_ece_of_calibrated_predictions():
    # On calibrated data of size n, the observed ECE and the noise floor are both
    # pure sampling noise, so they should agree on average (over repeated draws).
    rng = np.random.default_rng(7)
    observed, floor = [], []
    for _ in range(40):
        logits, labels = sample_logits_and_labels(3000, rng=rng)
        p = softmax(logits)
        observed.append(expected_calibration_error(p, labels))
        floor.append(ece_noise_floor(p, rng=rng))
    assert 0.005 < np.mean(floor) < 0.05  # small but clearly above 0 at n = 3000
    assert abs(np.mean(observed) - np.mean(floor)) < 0.004


def test_ece_noise_floor_is_below_real_miscalibration():
    logits, labels = sample_logits_and_labels(3000, rng=np.random.default_rng(8))
    over = softmax(logits * 3.0)
    assert expected_calibration_error(over, labels) > 3 * ece_noise_floor(
        over, rng=np.random.default_rng(0)
    )


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_ece_detects_overconfidence(calibrated_data, strategy):
    logits, labels = calibrated_data
    overconfident = softmax(logits * 3.0)  # same ranking, sharper probabilities
    assert expected_calibration_error(overconfident, labels, strategy=strategy) > 0.05


# --- Temperature scaling recovers a known temperature ----------------------------


@pytest.mark.parametrize("true_t", [0.5, 1.0, 2.5])
def test_temperature_scaling_recovers_known_temperature(calibrated_data, true_t):
    logits, labels = calibrated_data
    # A model that reports logits * T has "temperature 1/T" relative to the truth;
    # dividing its logits by T recovers the calibrated ones, so T is what we should fit.
    distorted = logits * true_t
    t_hat = fit_temperature(distorted, labels)
    assert t_hat == pytest.approx(true_t, rel=0.03)


def test_temperature_scaling_fixes_ece_but_not_accuracy(calibrated_data):
    logits, labels = calibrated_data
    distorted = logits * 2.5
    t_hat = fit_temperature(distorted, labels)
    before = calibration_summary(softmax(distorted), labels)
    after = calibration_summary(softmax(distorted, t_hat), labels)
    assert after["accuracy"] == before["accuracy"]
    assert after["ece"] < 0.01 < before["ece"]
    assert after["nll"] < before["nll"]
    assert after["brier"] < before["brier"]


def test_softmax_rejects_nonpositive_temperature():
    with pytest.raises(ValueError):
        softmax(np.zeros((1, 4)), temperature=0.0)
