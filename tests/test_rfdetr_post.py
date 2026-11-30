"""Known-answer test for the RF-DETR post-processing (src/rfdetr_appendix.postprocess)."""
import numpy as np

from src.rfdetr_appendix import postprocess


def test_topk_order_labels_and_boxes():
    # 2 queries x 3 classes. Highest prob: query 1 class 2 (logit 3), then query 0 class 0 (logit 1).
    logits = np.array([[1.0, -5.0, -5.0], [-5.0, -5.0, 3.0]])
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.25, 0.75, 0.5, 0.5]])  # cxcywh, normalised
    xyxy, score, label, query = postprocess(boxes, logits, (100, 200))  # h=100, w=200
    assert list(query[:2]) == [1, 0] and list(label[:2]) == [2, 0]
    assert np.isclose(score[0], 1 / (1 + np.exp(-3.0)))
    # query 1: cx=50px, cy=75px, w=100px, h=50px -> [0, 50, 100, 100]
    assert np.allclose(xyxy[0], [0, 50, 100, 100])
    # query 0: cx=100, cy=50, w=40, h=40 -> [80, 30, 120, 70]
    assert np.allclose(xyxy[1], [80, 30, 120, 70])
    assert len(score) == 6 and np.all(np.diff(score) <= 0)
