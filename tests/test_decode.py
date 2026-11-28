"""Known-answer tests for src/decode.py (NumPy only; the torch NMS path is checked in phase0_sanity)."""
import numpy as np
import pytest

from src import decode as D


def test_anchor_count_and_order():
    pts, s = D.make_anchors([(80, 80), (40, 40), (20, 20)])
    assert len(pts) == 8400 and len(s) == 8400
    # First anchor: P3 cell (0,0) centre; second: next column (x increases first, row-major).
    np.testing.assert_allclose(pts[0], [0.5, 0.5])
    np.testing.assert_allclose(pts[1], [1.5, 0.5])
    np.testing.assert_allclose(pts[80], [0.5, 1.5])
    assert s[0] == 8 and s[6400] == 16 and s[-1] == 32


def test_decode_box_hand_value():
    # Anchor at (2.5, 3.5) grid units, stride 8, distances l=1,t=2,r=3,b=4 -> grid xyxy (1.5,1.5,5.5,7.5) -> *8
    box = D.decode_boxes(np.array([[1, 2, 3, 4.0]]), np.array([[2.5, 3.5]]), np.array([8.0]))
    np.testing.assert_allclose(box, [[12, 12, 44, 60]])


def test_concat_levels_order():
    p3 = np.arange(2 * 2 * 2).reshape(2, 2, 2)  # C=2, H=W=2
    p4 = np.arange(2 * 1 * 1).reshape(2, 1, 1) + 100
    out = D.concat_levels([p3, p4])
    assert out.shape == (5, 2)
    np.testing.assert_array_equal(out[:, 0], [0, 1, 2, 3, 100])


def test_one2one_topk_matches_bruteforce():
    rng = np.random.default_rng(0)
    scores = rng.random((50, 6)) ** 4
    boxes = rng.random((50, 4))
    d = D.postprocess_one2one(boxes, scores, max_det=10, conf=-1)
    # Brute force of the same two-stage rule: top-10 anchors by max score, then top-10 pairs among them.
    top_anchors = np.argsort(-scores.max(1))[:10]
    pairs = sorted(((scores[a, c], a, c) for a in top_anchors for c in range(6)), reverse=True)[:10]
    np.testing.assert_allclose(d["scores"], [p[0] for p in pairs])
    np.testing.assert_array_equal(d["anchor"], [p[1] for p in pairs])
    np.testing.assert_array_equal(d["cls"], [p[2] for p in pairs])
    np.testing.assert_allclose(d["boxes"], boxes[d["anchor"]])


def test_one2one_can_emit_two_classes_from_one_anchor():
    scores = np.array([[0.9, 0.8], [0.1, 0.05]])
    d = D.postprocess_one2one(np.zeros((2, 4)), scores, max_det=2, conf=0.001)
    np.testing.assert_array_equal(d["anchor"], [0, 0])
    np.testing.assert_array_equal(d["cls"], [0, 1])


def test_one2one_conf_filter():
    scores = np.array([[0.5], [0.0005]])
    d = D.postprocess_one2one(np.zeros((2, 4)), scores, max_det=300, conf=0.001)
    assert len(d["scores"]) == 1


def test_scale_to_original_inverts_letterbox():
    # 1280x640 image -> ratio 0.5, resized 640x320, padded 160 top.
    orig = np.array([[100, 200, 300, 400.0]])
    model_space = orig * 0.5 + np.array([0, 160, 0, 160])
    back = D.scale_to_original(model_space, 0.5, (0, 160), (640, 1280))
    np.testing.assert_allclose(back, orig)


def test_scale_to_original_clips():
    back = D.scale_to_original(np.array([[-10, -10, 700, 700.0]]), 1.0, (0, 0), (600, 650))
    np.testing.assert_allclose(back, [[0, 0, 650, 600]])


def test_sigmoid_extremes_finite():
    with np.errstate(over="ignore"):
        s = D.sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert s[1] == pytest.approx(0.5) and s[0] == pytest.approx(0) and s[2] == pytest.approx(1)
