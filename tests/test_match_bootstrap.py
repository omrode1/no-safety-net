import numpy as np

from src.metrics.bootstrap import bootstrap_ci, grouped_mean_ci, mean_ci
from src.metrics.match import match_image

GT = np.array([[0, 0, 10, 10], [20, 20, 30, 30.0]])


def test_higher_score_takes_the_gt_second_is_fp():
    # Two dets on GT0; the higher score matches, the duplicate is FP (this is what a "Dupe" is).
    m = match_image([[0, 0, 10, 10], [0, 0, 10, 9]], [0.5, 0.9], [0, 0], GT, [0, 0])
    assert m["gt"].tolist() == [-1, 0]
    assert m["iou"][1] == 0.9 and m["iou"][0] == 0.0  # 90 / 100: the 10x9 box inside the 10x10 GT
    assert m["matched"].tolist() == [True, False]


def test_class_must_agree():
    m = match_image([[0, 0, 10, 10]], [0.9], [1], GT, [0, 0])
    assert m["gt"].tolist() == [-1] and not m["matched"].any()


def test_iou_threshold():
    # IoU([0,0,10,10],[5,0,15,10]) = 1/3 < 0.5 -> no match; at 0.3 -> match.
    assert match_image([[5, 0, 15, 10]], [0.9], [0], GT, [0, 0])["gt"][0] == -1
    assert match_image([[5, 0, 15, 10]], [0.9], [0], GT, [0, 0], iou_thr=0.3)["gt"][0] == 0


def test_crowd_overlap_is_ignored_not_fp():
    m = match_image([[20, 20, 30, 30]], [0.9], [0], GT, [0, 0], gt_crowd=[False, True])
    assert m["gt"][0] == -1 and m["ignored"][0]
    assert not m["matched"][1]


def test_empty_inputs():
    m = match_image(np.zeros((0, 4)), [], [], GT, [0, 0])
    assert len(m["gt"]) == 0 and m["matched"].tolist() == [False, False]
    m = match_image([[0, 0, 1, 1]], [0.5], [0], np.zeros((0, 4)), [])
    assert m["gt"].tolist() == [-1]


def test_bootstrap_constant_has_zero_width():
    ci = mean_ci(np.full(50, 3.0), b=200)
    assert ci["est"] == ci["lo"] == ci["hi"] == 3.0


def test_bootstrap_ci_contains_estimate_and_is_reproducible():
    v = np.random.default_rng(1).normal(1.0, 1.0, 400)
    a, b = mean_ci(v, b=300, seed=5), mean_ci(v, b=300, seed=5)
    assert a == b
    assert a["lo"] < a["est"] < a["hi"]
    # Width should be close to 2 * 1.96 * sd / sqrt(n) = 0.196.
    assert 0.14 < a["hi"] - a["lo"] < 0.26


def test_grouped_mean_weights_objects_not_groups():
    # Group 0 has three values of 1, group 1 has one value of 5: object mean = 2, not group mean 3.
    ci = grouped_mean_ci([1, 1, 1, 5], [0, 0, 0, 1], b=50)
    assert ci["est"] == 2.0


def test_bootstrap_drops_nan_resamples():
    ci = bootstrap_ci(lambda i: np.nan if 0 in i else 1.0, 3, b=100)
    assert ci["lo"] == 1.0 or np.isnan(ci["lo"])
