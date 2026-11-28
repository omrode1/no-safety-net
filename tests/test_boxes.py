"""Known-answer tests for box IoU. Every value here can be checked by hand."""
import numpy as np
import pytest

from src.metrics.boxes import box_iou, paired_iou


def test_identical_boxes_iou_one():
    b = np.array([[0, 0, 10, 10]])
    assert box_iou(b, b)[0, 0] == pytest.approx(1.0)


def test_disjoint_boxes_iou_zero():
    assert box_iou([[0, 0, 10, 10]], [[20, 20, 30, 30]])[0, 0] == 0.0


def test_half_overlap():
    # Intersection 50, union 100 + 100 - 50 = 150 -> 1/3.
    assert box_iou([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(1 / 3)


def test_contained_box():
    # Inner area 25 inside outer area 100 -> 0.25.
    assert box_iou([[0, 0, 10, 10]], [[0, 0, 5, 5]])[0, 0] == pytest.approx(0.25)


def test_pairwise_shape_and_symmetry():
    a = np.array([[0, 0, 10, 10], [5, 5, 15, 15]])
    b = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [5, 0, 15, 10]])
    m = box_iou(a, b)
    assert m.shape == (2, 3)
    np.testing.assert_allclose(m, box_iou(b, a).T)


def test_degenerate_box_gives_zero_not_nan():
    m = box_iou([[5, 5, 5, 5]], [[5, 5, 5, 5]])  # zero-area box against itself
    assert m[0, 0] == 0.0 and not np.isnan(m).any()


def test_inverted_box_treated_as_empty():
    # x2 < x1 can come out of a badly quantized regression; it must not count as area.
    assert box_iou([[10, 10, 0, 0]], [[0, 0, 10, 10]])[0, 0] == 0.0


def test_paired_matches_diagonal_of_pairwise():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, (50, 2))
    wh = rng.uniform(1, 50, (50, 2))
    a = np.hstack([xy, xy + wh])
    b = a + rng.normal(0, 3, a.shape)
    np.testing.assert_allclose(paired_iou(a, b), np.diag(box_iou(a, b)))


def test_paired_length_mismatch_raises():
    with pytest.raises(ValueError):
        paired_iou(np.zeros((2, 4)), np.zeros((3, 4)))
