"""Round-trip of the dump shard format: what _flush writes, load_candidate_anchors reads back."""
import numpy as np

from src.dump import _flush, _new_buf, load_candidate_anchors
from src.heads import HEADS


def _fake_buf():
    buf = _new_buf()
    rng = np.random.default_rng(0)
    for iid, n in ((7, 3), (9, 5)):
        buf["image_id"].append(iid)
        buf["ratio"].append(0.5)
        buf["pad"].append((0, 80))
        buf["hw"].append((480, 640))
        for h in HEADS:
            anchors = np.sort(rng.choice(8400, n, replace=False)).astype(np.int32)
            buf[h]["cand"].append({"anchor": anchors, "logits": rng.normal(size=(n, 80)).astype(np.float32),
                                   "box": rng.random((n, 4)).astype(np.float32)})
            buf[h]["dets"].append({"anchor": anchors[:2], "box": rng.random((2, 4)).astype(np.float32),
                                   "score": np.array([0.9, 0.1], np.float32), "cls": np.array([1, 2], np.int16)})
    return buf


def test_round_trip(tmp_path):
    buf = _fake_buf()
    _flush(tmp_path / "shard_000.npz", buf)
    ref = load_candidate_anchors(tmp_path)
    for h in HEADS:
        assert set(ref[h]) == {7, 9}
        np.testing.assert_array_equal(ref[h][7], buf[h]["cand"][0]["anchor"])
        np.testing.assert_array_equal(ref[h][9], buf[h]["cand"][1]["anchor"])


def test_offsets_slice_logits(tmp_path):
    buf = _fake_buf()
    _flush(tmp_path / "shard_000.npz", buf)
    z = np.load(tmp_path / "shard_000.npz")
    off = z["o2o_cand_offsets"]
    np.testing.assert_array_equal(off, [0, 3, 8])
    np.testing.assert_array_equal(z["o2o_cand_logits"][off[1]:off[2]], buf["o2o"]["cand"][1]["logits"])
    assert z["o2m_dets_offsets"].tolist() == [0, 2, 4]
