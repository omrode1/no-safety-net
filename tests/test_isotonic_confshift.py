import numpy as np
import pytest

from src.metrics.conf_shift import gt_anchor_logit_shift
from src.metrics.isotonic import Isotonic


def test_isotonic_already_monotone_is_identity_on_points():
    x = np.array([0.1, 0.2, 0.3])
    np.testing.assert_allclose(Isotonic().fit(x, x).predict(x), x)


def test_isotonic_pools_a_violation():
    # y = [1, 3, 2]: last two violate -> pooled to 2.5
    m = Isotonic().fit([1, 2, 3], [1, 3, 2])
    np.testing.assert_allclose(m.predict([1, 2, 3]), [1, 2.5, 2.5])


def test_isotonic_weights_and_clamp():
    # weights 1 and 3 on a violating pair -> (5*1 + 1*3)/4 = 2
    m = Isotonic().fit([0, 1], [5, 1], w=[1, 3])
    np.testing.assert_allclose(m.predict([0, 1]), [2, 2])
    # outside the fitted range: slope-1 continuation from the end value, not clamping
    np.testing.assert_allclose(m.predict([-10, 10]), [2 - 10, 2 + 9])


def test_isotonic_identity_fit_stays_identity_outside_range():
    m = Isotonic().fit([0.2, 0.5, 0.8], [0.2, 0.5, 0.8])
    np.testing.assert_allclose(m.predict([0.05, 0.95]), [0.05, 0.95])


def test_isotonic_output_is_monotone():
    rng = np.random.default_rng(0)
    x = rng.random(200)
    y = x + rng.normal(0, 0.3, 200)
    p = Isotonic().fit(x, y).predict(np.sort(rng.random(500)))
    assert np.all(np.diff(p) >= -1e-12)


GT = np.array([[0, 0, 10, 10.0]])


def test_logit_shift_reads_quantized_value_at_reference_top_anchors():
    ref_anchor = np.array([3, 7, 9])
    ref_box = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [50, 50, 60, 60.0]])
    ref_logits = np.zeros((3, 2)); ref_logits[:, 1] = [2.0, 1.0, 5.0]  # anchor 9 does not overlap the GT
    q_anchor = np.array([1, 3, 7, 9])
    q_logits = np.zeros((4, 2)); q_logits[:, 1] = [9.0, 1.5, 1.2, 0.0]
    r = gt_anchor_logit_shift(ref_anchor, ref_box, ref_logits, q_anchor, q_logits, GT, [1])
    assert r["ref_top1"][0] == 2.0
    assert r["d_top1"][0] == pytest.approx(1.5 - 2.0)   # anchor 3
    assert r["d_top2"][0] == pytest.approx(1.2 - 1.0)   # anchor 7


def test_logit_shift_single_and_no_overlap_and_crowd():
    r = gt_anchor_logit_shift([4], [[0, 0, 10, 10]], [[0.0, 3.0]], [4], [[0.0, 2.0]], GT, [1])
    assert r["d_top1"][0] == pytest.approx(-1.0) and np.isnan(r["d_top2"][0])
    r = gt_anchor_logit_shift([4], [[40, 40, 50, 50]], [[0.0, 3.0]], [4], [[0.0, 2.0]], GT, [1])
    assert np.isnan(r["d_top1"][0])
    r = gt_anchor_logit_shift([4], [[0, 0, 10, 10]], [[0.0, 3.0]], [4], [[0.0, 2.0]], GT, [1], gt_crowd=[True])
    assert len(r["d_top1"]) == 0
