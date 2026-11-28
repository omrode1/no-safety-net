import numpy as np

from src.weightbits import fake_quant_weights


def test_4bit_levels_hand_values():
    # channel max 7 -> 4-bit symmetric step s = 7/7 = 1: values round to integers in [-7, 7]
    w = np.array([[7.0, 2.4, -3.6, 0.49]])
    np.testing.assert_allclose(fake_quant_weights(w, 4), [[7, 2, -4, 0]])


def test_per_channel_scales_are_independent():
    w = np.array([[1.0, 0.5], [100.0, 49.0]])
    q = fake_quant_weights(w, 3)  # qmax 3: ch0 step 1/3, ch1 step 100/3
    np.testing.assert_allclose(q[0], [1.0, 2 / 3], atol=1e-6)
    np.testing.assert_allclose(q[1], [100.0, 100 / 3 * 1], atol=1e-4)  # 49 / 33.33 = 1.47 -> 1


def test_number_of_distinct_levels_and_shape():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(8, 3, 3, 3)).astype(np.float32)
    q = fake_quant_weights(w, 4)
    assert q.shape == w.shape and q.dtype == np.float32
    for c in range(8):
        assert len(np.unique(q[c])) <= 15  # 2*7 + 1 levels


def test_zero_channel_and_high_bits_identity():
    w = np.zeros((2, 4), np.float32)
    np.testing.assert_array_equal(fake_quant_weights(w, 4), w)
    x = np.random.default_rng(1).normal(size=(3, 5)).astype(np.float32)
    assert fake_quant_weights(x, 32) is x
