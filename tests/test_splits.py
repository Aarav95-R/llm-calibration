import numpy as np
import pytest

from llm_calibration.splits import three_way_split


def test_split_is_a_partition():
    s = three_way_split(14042, seed=0)
    allidx = np.concatenate(list(s.values()))
    assert len(allidx) == 14042
    assert np.array_equal(np.sort(allidx), np.arange(14042))


def test_split_sizes():
    s = three_way_split(1000, seed=3, fractions=(0.2, 0.3, 0.5))
    assert [len(s[k]) for k in ("fit_t", "cal", "test")] == [200, 300, 500]


def test_split_is_deterministic_and_seed_dependent():
    a, b, c = three_way_split(500, 1), three_way_split(500, 1), three_way_split(500, 2)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["test"], c["test"])


@pytest.mark.parametrize("fr", [(0.5, 0.5, 0.5), (0.0, 0.5, 0.5), (0.5, 0.5)])
def test_bad_fractions_raise(fr):
    with pytest.raises(ValueError):
        three_way_split(100, 0, fr)
