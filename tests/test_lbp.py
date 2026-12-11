"""Test phần TV1: tiền xử lý, căn chỉnh, LBP, che khuất."""
import numpy as np
import pytest

from conftest import call_or_skip
from src import lbp, occlusion, preprocess


# ------------------------------- LBP -------------------------------

def test_lbp_basic_known_value():
    img = np.array([[5, 9, 1],
                    [4, 6, 7],
                    [2, 3, 8]], dtype=np.float32)
    codes = call_or_skip(lbp.lbp_basic, img)
    # Lân cận theo thứ tự bit 0..7: 5,9,1,7,8,3,2,4 so với tâm 6 -> 0,1,0,1,1,0,0,0
    assert codes.shape == (1, 1)
    assert int(codes[0, 0]) == 0b00011010


def test_lbp_basic_matches_naive_loop():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 6, (9, 11)).astype(float)   # nhiều giá trị bằng nhau -> kiểm tra quy tắc >=
    codes = lbp.lbp_basic(img)
    for i in range(1, 8):
        for j in range(1, 10):
            ref = sum(int(img[i + dy, j + dx] >= img[i, j]) << p for p, (dy, dx) in enumerate(lbp.NEIGHBORS))
            assert codes[i - 1, j - 1] == ref


def test_lbp_monotonic_invariance():
    """LBP bất biến với biến đổi độ sáng đơn điệu tăng."""
    img = np.random.default_rng(1).random((20, 20))
    assert np.array_equal(lbp.lbp_basic(img), lbp.lbp_basic(0.5 * img ** 2 + 0.1))


def test_uniform_lut_has_59_bins():
    lut = call_or_skip(lbp.build_uniform_lut, 8)
    assert lut.shape == (256,) and lut.max() + 1 == 59
    assert lut[0] != lut[0b01010101]            # 0 là uniform, 01010101 (U=8) thì không
    assert lut[0b01010101] == lut[0b00100101] == 58


def test_ri_lut_has_36_bins():
    lut = call_or_skip(lbp.build_rotation_invariant_lut, 8)
    assert lut.shape == (256,) and len(np.unique(lut)) == 36
    assert lut[0b00000001] == lut[0b10000000]


def test_riu2_lut_has_10_bins():
    lut = lbp.build_riu2_lut(8)
    assert lut.max() + 1 == 10
    assert lut[0b00000111] == lut[0b11100000] == 3 and lut[0b01010101] == 9


def test_lut_sizes_general_P():
    assert lbp.build_uniform_lut(16).max() + 1 == 16 * 15 + 3
    assert lbp.build_riu2_lut(12).max() + 1 == 14


def test_circular_axial_bits_match_basic():
    """Với P=8, R=1 bốn điểm trên trục (bit 1,3,5,7) trùng lưới nên phải khớp LBP cơ bản."""
    img = np.random.default_rng(2).random((15, 17))
    a, b = lbp.lbp_basic(img), lbp.lbp_circular(img, 8, 1)
    assert a.shape == b.shape
    assert np.array_equal(a & 0b10101010, b & 0b10101010)


def test_circular_shapes():
    img = np.random.default_rng(3).random((30, 24))
    assert lbp.lbp_circular(img, 16, 2).shape == (26, 20)
    assert lbp.lbp_circular(img, 8, 2.5).max() < 256


def test_grid_histogram_layout():
    codes = np.zeros((10, 10), dtype=int)
    codes[:5, 5:] = 2                                  # ô (0,1) toàn mã 2
    h = lbp.grid_histogram(codes, 4, (2, 2)).reshape(2, 2, 4)
    assert np.allclose(h[0, 0], [1, 0, 0, 0]) and np.allclose(h[0, 1], [0, 0, 1, 0])
    raw = lbp.grid_histogram(codes, 4, (2, 2), normalize=False)
    assert raw.sum() == 100


def test_extractor_output_shape(faces):
    X, _, _ = faces
    F = call_or_skip(lbp.LBPExtractor("uniform", (4, 4)).fit_transform, X[:5])
    assert F.shape == (5, 4 * 4 * 59)
    assert np.allclose(F.reshape(5, 16, 59).sum(-1), 1.0, atol=1e-5)
    for method, bins in [("basic", 256), ("ri", 36), ("riu2", 10)]:
        assert lbp.LBPExtractor(method, (3, 3)).transform(X[:2]).shape == (2, 9 * bins)
    assert lbp.LBPExtractor("riu2", (3, 3), P=16, R=2).transform(X[:2]).shape == (2, 9 * 18)


def test_ri_invariant_to_rotation_90():
    """riu2 trên vùng giữa: xoay ảnh 90° thì histogram toàn ảnh gần như không đổi."""
    img = np.random.default_rng(4).random((40, 40))
    h1 = lbp.grid_histogram(*lbp.lbp_image(img, "riu2"), grid=(1, 1))
    h2 = lbp.grid_histogram(*lbp.lbp_image(np.rot90(img), "riu2"), grid=(1, 1))
    assert np.allclose(h1, h2)


# ------------------------------- Tiền xử lý -------------------------------

def test_equalize_hist_range(faces):
    X, _, _ = faces
    out = call_or_skip(preprocess.equalize_hist, X[0] * 0.3 + 0.2)
    assert out.shape == X[0].shape and out.min() >= 0 and out.max() <= 1
    assert np.ptp(out) > 0.9  # được kéo giãn gần hết dải


def test_equalize_hist_matches_opencv():
    cv2 = pytest.importorskip("cv2")
    img_u8 = np.random.default_rng(5).normal(100, 20, (60, 50)).clip(0, 255).astype(np.uint8)
    mine = preprocess.equalize_hist(img_u8 / 255.0) * 255
    ref = cv2.equalizeHist(img_u8).astype(float)
    assert np.max(np.abs(mine - ref)) <= 1.0


def test_equalize_constant_image():
    img = np.full((8, 8), 0.4, np.float32)
    assert np.allclose(preprocess.equalize_hist(img), img)


def test_to_gray():
    rgb = np.zeros((4, 4, 3), np.uint8)
    rgb[..., 1] = 255
    assert np.allclose(preprocess.to_gray(rgb), 0.587, atol=1e-6)


def _blob_centers(img):
    """Tâm 2 đốm sáng (nửa trái / nửa phải ảnh)."""
    H, W = img.shape
    res = []
    for sl in (slice(0, W // 2), slice(W // 2, W)):
        part = img[:, sl]
        ys, xs = np.nonzero(part > 0.5)
        res.append((xs.mean() + sl.start, ys.mean()))
    return res


def test_align_by_eyes_puts_eyes_at_canonical_position():
    pytest.importorskip("cv2")
    H, W = 120, 100
    yy, xx = np.mgrid[0:H, 0:W]
    L, R = (30.0, 50.0), (70.0, 66.0)                 # mắt phải thấp hơn: mặt nghiêng
    img = np.zeros((H, W), np.float32)
    for cx, cy in (L, R):
        img += np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 2.5 ** 2))
    out = preprocess.align_by_eyes(img, L, R, out_size=(92, 112))
    (lx, ly), (rx, ry) = _blob_centers(out)
    assert abs(ly - ry) < 1.0                          # 2 mắt nằm ngang
    assert abs(ly - preprocess.EYE_Y * 112) < 1.5
    assert abs((rx - lx) - preprocess.EYE_DIST * 92) < 1.5
    assert abs((lx + rx) / 2 - 46) < 1.5


def test_align_face_fallback_returns_right_size():
    pytest.importorskip("cv2")
    img = np.random.default_rng(6).random((70, 60)).astype(np.float32)
    out, ok = preprocess.align_face(img, (46, 56), return_success=True)
    assert out.shape == (56, 46) and isinstance(ok, bool)


def test_preprocess_dataset_info(faces):
    X, _, _ = faces
    Xp, info = preprocess.preprocess_dataset(X[:4], size=(30, 36), return_info=True)
    assert Xp.shape == (4, 36, 30) and info["n_align_fail"] == 0


# ------------------------------- Che khuất -------------------------------

@pytest.mark.parametrize("kind", occlusion.KINDS)
def test_occlusion_changes_only_part(kind, faces):
    X, _, _ = faces
    Xo = occlusion.occlude_dataset(X[:3], kind)
    assert Xo.shape == X[:3].shape
    changed = np.mean(~np.isclose(Xo, X[:3]))
    assert 0.03 < changed < 0.5
    assert np.array_equal(occlusion.occlude_dataset(X[:3], kind), Xo)   # tái lặp được
