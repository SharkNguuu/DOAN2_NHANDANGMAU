"""Test phần TV1 – skipped cho tới khi cài đặt xong."""
import numpy as np

from conftest import call_or_skip
from src import lbp, preprocess


def test_lbp_basic_known_value():
    img = np.array([[5, 9, 1],
                    [4, 6, 7],
                    [2, 3, 8]], dtype=np.float32)
    codes = call_or_skip(lbp.lbp_basic, img)
    # Lân cận theo thứ tự bit 0..7: 5,9,1,7,8,3,2,4 so với tâm 6 -> 0,1,0,1,1,0,0,0
    assert codes.shape == (1, 1)
    assert int(codes[0, 0]) == 0b00011010


def test_uniform_lut_has_59_bins():
    lut = call_or_skip(lbp.build_uniform_lut, 8)
    assert lut.shape == (256,) and lut.max() + 1 == 59


def test_ri_lut_has_36_bins():
    lut = call_or_skip(lbp.build_rotation_invariant_lut, 8)
    assert lut.shape == (256,) and len(np.unique(lut)) == 36
    assert lut[0b00000001] == lut[0b10000000]


def test_extractor_output_shape(faces):
    X, _, _ = faces
    F = call_or_skip(lbp.LBPExtractor("uniform", (4, 4)).fit_transform, X[:5])
    assert F.shape == (5, 4 * 4 * 59)
    assert np.allclose(F.reshape(5, 16, 59).sum(-1), 1.0, atol=1e-5)


def test_equalize_hist_range(faces):
    X, _, _ = faces
    out = call_or_skip(preprocess.equalize_hist, X[0] * 0.3 + 0.2)
    assert out.shape == X[0].shape and out.min() >= 0 and out.max() <= 1
    assert np.ptp(out) > 0.9  # được kéo giãn gần hết dải
