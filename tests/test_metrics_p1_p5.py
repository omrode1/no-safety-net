"""Known-answer tests for P1-P5 metric primitives. Every expected value is worked out by hand in a comment."""
import numpy as np
import pytest

from src.metrics.calib import class_averaged_ece, ece
from src.metrics.drift import anchor_drift, lookup
from src.metrics.gap import dets_as_class_scores, score_gaps
from src.metrics.oppoint import best_threshold, counts, f1, flips, image_record, lrp
from src.metrics.rank import kendall_topk, topk_jaccard

# ---------- P1 drift ----------

def test_drift_identical_boxes_is_one_and_filters_low_scores():
    ref_a = np.array([3, 7, 9])
    box = np.array([[0, 0, 10, 10], [0, 0, 4, 4], [5, 5, 6, 6.0]])
    out = anchor_drift(ref_a, box, [0.9, 0.05, 0.5], ref_a, box, min_score=0.1)
    np.testing.assert_allclose(out, [1.0, 1.0])  # anchor 7 dropped (score 0.05 < 0.1)


def test_drift_uses_matching_anchor_not_position():
    ref_a, ref_b = np.array([5]), np.array([[0, 0, 10, 10.0]])
    q_a = np.array([1, 5, 8])  # quantized dump holds extra anchors; anchor 5 is at position 1
    q_b = np.array([[50, 50, 60, 60], [0, 0, 10, 5], [0, 0, 1, 1.0]])
    np.testing.assert_allclose(anchor_drift(ref_a, ref_b, [0.9], q_a, q_b), [0.5])  # 50/100


def test_lookup_missing_anchor_raises():
    with pytest.raises(KeyError):
        lookup(np.array([1, 2, 3]), np.array([4]))

# ---------- P2 gap ----------

GT = np.array([[0, 0, 10, 10.0]])


def test_gap_top1_minus_top2_for_gt_class_only():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [0, 0, 9, 10], [50, 50, 60, 60.0]])
    s = np.zeros((4, 3))
    s[:, 1] = [0.9, 0.3, 0.6, 0.99]  # 4th box does not overlap the GT
    s[:, 2] = [0.0, 0.95, 0.0, 0.0]   # other class: must be ignored
    g = score_gaps(boxes, s, GT, [1])
    assert g["top1"][0] == 0.9 and g["top2"][0] == 0.6
    assert g["gap"][0] == pytest.approx(0.3) and g["n_overlap"][0] == 3


def test_gap_single_overlap_and_none():
    s = np.zeros((1, 2)); s[0, 0] = 0.7
    assert score_gaps([[0, 0, 10, 10]], s, GT, [0])["gap"][0] == pytest.approx(0.7)
    assert np.isnan(score_gaps([[40, 40, 50, 50]], s, GT, [0])["gap"][0])


def test_gap_skips_crowd_and_dets_matrix():
    m = dets_as_class_scores([0.8, 0.5], [2, 2], n_classes=3)
    assert m.tolist() == [[0, 0, 0.8], [0, 0, 0.5]]
    g = score_gaps([[0, 0, 10, 10], [0, 1, 10, 10]], m, [[0, 0, 10, 10], [0, 0, 10, 10.0]], [2, 2], [False, True])
    assert len(g["gap"]) == 1 and g["gap"][0] == pytest.approx(0.3)

# ---------- P3 rank ----------

def test_kendall_identical_and_reversed():
    a = np.arange(5)
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    assert kendall_topk(a, s, a, s, k=5) == pytest.approx(1.0)
    assert kendall_topk(a, s, a, s[::-1], k=5) == pytest.approx(-1.0)


def test_kendall_one_swap_of_three():
    a = np.arange(3)
    # pairs: (0,1) concordant? q: 0.8 < 0.9 -> discordant; (0,2) concordant; (1,2) concordant -> (2-1)/3
    assert kendall_topk(a, [0.9, 0.8, 0.7], a, [0.8, 0.9, 0.7], k=3) == pytest.approx(1 / 3)


def test_jaccard_topk():
    a = np.arange(4)
    # ref top-2 = {0,1}; q top-2 = {1,2} -> |{1}| / |{0,1,2}| = 1/3
    assert topk_jaccard(a, [0.9, 0.8, 0.1, 0.0], a, [0.1, 0.8, 0.9, 0.0], k=2) == pytest.approx(1 / 3)

# ---------- P4 calibration ----------

def test_ece_perfect_and_hand_value():
    assert ece([0.2, 0.2, 0.8, 0.8], [0.2, 0.2, 0.8, 0.8]) == pytest.approx(0)
    # two bins: {0.9, 0.9} target mean 0.5 -> 0.4 ; {0.1} target 0 -> 0.1 ; weighted (2*0.4 + 1*0.1)/3 = 0.3
    assert ece([0.9, 0.9, 0.1], [1, 0, 0], n_bins=10) == pytest.approx(0.3)


def test_ece_score_one_goes_in_last_bin():
    assert ece([1.0], [1.0], n_bins=25) == pytest.approx(0.0)


def test_class_averaged_ece_is_mean_over_classes():
    # class 0 perfectly calibrated (0), class 1 error 0.5 -> mean 0.25 (not weighted by count)
    v = class_averaged_ece([0.5, 0.5, 0.5, 1.0], [0.5, 0.5, 0.5, 0.5], [0, 0, 0, 1], n_bins=10)
    assert v == pytest.approx(0.25)

# ---------- P5 operating point ----------

def _rec():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30.0]])
    dets = np.array([[0, 0, 10, 10], [0, 0, 10, 9], [20, 20, 30, 26], [60, 60, 70, 70.0]])
    # det0 TP (IoU 1) on GT0; det1 duplicate FP; det2 TP (IoU .6) on GT1; det3 background FP
    return image_record(dets, [0.9, 0.6, 0.4, 0.3], [0, 0, 0, 0], gt, [0, 0], [False, False])


def test_counts_at_thresholds():
    r = _rec()
    np.testing.assert_allclose(counts(r, 0.5), [1, 1, 1, 0.0])       # TP det0, FP det1, FN GT1
    np.testing.assert_allclose(counts(r, 0.35), [2, 1, 0, 0.4])      # + det2 (1 - 0.6 = 0.4)
    np.testing.assert_allclose(counts(r, 0.0), [2, 2, 0, 0.4])


def test_f1_lrp_hand_values():
    c = np.array([2, 1, 0, 0.4])
    assert f1(c) == pytest.approx(4 / 5)
    assert lrp(c) == pytest.approx((0.4 / 0.5 + 1 + 0) / 3)  # 0.6


def test_best_threshold_picks_f1_max():
    # t in (0.3, 0.4]: TP2 FP1 FN0 -> F1 .8 ; t <= .3: F1 4/6 ; t in (.4,.6]: TP1 FP1 FN1 -> .5
    assert best_threshold([_rec()], grid=np.array([0.25, 0.35, 0.5, 0.7])) == 0.35


def test_dupes():
    from src.metrics.oppoint import dupes

    r = _rec()
    assert r["dup"].tolist() == [False, True, False, False]  # det1 sits on GT0 already claimed by det0
    assert dupes(r, 0.5) == 1 and dupes(r, 0.7) == 0


def test_flips():
    r = _rec()
    q = dict(r, gt_score=np.array([0.9, 0.2]))  # quantized model scores GT1's detection lower
    assert flips(r, q, 0.35, 0.35) == {"lost": 1, "gained": 0, "n_gt": 2}
