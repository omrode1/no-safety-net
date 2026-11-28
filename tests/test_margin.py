import numpy as np
import pytest

from src.metrics.margin import cross_rate, logit, swap_rate


def test_logit_inverse_of_sigmoid():
    x = np.array([-3.0, 0.0, 2.5])
    np.testing.assert_allclose(logit(1 / (1 + np.exp(-x))), x, atol=1e-9)


def test_cross_rate_hand_values():
    # margins 0.5, 1, 2 with shifts -1, -1, -1 -> only the first crosses (0.5 - 1 < 0)
    assert cross_rate([0.5, 1.0, 2.0], [-1, -1, -1]) == pytest.approx(1 / 3)
    # exactly on the threshold (m + d == 0) is kept, like score >= t
    assert cross_rate([1.0], [-1.0]) == 0.0


def test_swap_rate_matches_bruteforce():
    rng = np.random.default_rng(0)
    m, d = rng.exponential(1.0, 60), rng.normal(-0.7, 1.0, 45)
    brute = np.mean(m[:, None] + d[None, :] < 0)
    assert swap_rate(m, d) == pytest.approx(brute)


def test_swap_rate_hand_value():
    # m = {0.5, 2}; d = {-1, 0}: pairs (0.5,-1) cross; others not -> 1/4
    assert swap_rate([2.0, 0.5], [-1.0, 0.0]) == pytest.approx(0.25)


def test_empty_is_nan():
    assert np.isnan(cross_rate([], [])) and np.isnan(swap_rate([], [1.0]))
