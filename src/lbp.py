"""[TV1] Local Binary Patterns – tự cài đặt.

Rubric 2 (1.5đ): LBP cơ bản + biến thể (uniform, rotation-invariant), histogram theo lưới ô.

Quy ước 8 lân cận (bán kính 1), đánh số theo chiều kim đồng hồ bắt đầu từ góc trên-trái:
    bit:  0 1 2
          7 c 3
          6 5 4
code = sum_{p} s(g_p - g_c) * 2^p, với s(x) = 1 nếu x >= 0.
"""
from __future__ import annotations

import numpy as np

# Độ lệch (dy, dx) của 8 lân cận theo thứ tự bit ở trên
NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def lbp_basic(img: np.ndarray) -> np.ndarray:
    """TODO(TV1): LBP cơ bản 3×3 -> ảnh mã (H-2, W-2), giá trị 0..255.

    Gợi ý vector hoá: với mỗi (dy, dx) trong NEIGHBORS, cắt ảnh dịch tương ứng
    và so sánh với ảnh trung tâm img[1:-1, 1:-1], cộng dồn (>= ) << p.
    """
    raise NotImplementedError("TV1: cài đặt lbp_basic")


def build_uniform_lut(P: int = 8) -> np.ndarray:
    """TODO(TV1): Bảng tra 2^P phần tử: mã uniform (<= 2 lần chuyển 0/1 vòng tròn) -> chỉ số 0..P*(P-1)+1,
    mọi mã không uniform -> chỉ số cuối. Với P=8: 59 bin.
    """
    raise NotImplementedError("TV1: cài đặt build_uniform_lut")


def build_rotation_invariant_lut(P: int = 8) -> np.ndarray:
    """TODO(TV1): Bảng tra mã -> min trên mọi phép xoay vòng bit (LBP^ri), rồi đánh lại chỉ số liên tiếp.
    Với P=8: 36 bin.
    """
    raise NotImplementedError("TV1: cài đặt build_rotation_invariant_lut")


def lbp_image(img: np.ndarray, method: str = "uniform") -> tuple[np.ndarray, int]:
    """Trả về (ảnh mã đã ánh xạ, số bin). method ∈ {"basic", "uniform", "ri"}."""
    codes = lbp_basic(img)
    if method == "basic":
        return codes, 256
    if method == "uniform":
        lut = build_uniform_lut(8)
    elif method == "ri":
        lut = build_rotation_invariant_lut(8)
    else:
        raise ValueError(f"method không hợp lệ: {method}")
    return lut[codes], int(lut.max()) + 1


def grid_histogram(codes: np.ndarray, n_bins: int, grid: tuple[int, int] = (7, 7),
                   normalize: bool = True) -> np.ndarray:
    """TODO(TV1): Chia ảnh mã thành grid=(rows, cols) ô, tính histogram n_bins mỗi ô
    (chuẩn hoá L1 nếu normalize), nối lại -> vector dài rows*cols*n_bins.
    """
    raise NotImplementedError("TV1: cài đặt grid_histogram")


class LBPExtractor:
    """Bộ trích đặc trưng LBP theo giao diện chung: fit / transform / fit_transform.

    X: (N, H, W) -> (N, grid[0]*grid[1]*n_bins)
    """

    def __init__(self, method: str = "uniform", grid: tuple[int, int] = (7, 7)):
        self.method = method
        self.grid = grid

    def fit(self, X, y=None):
        return self  # LBP không cần học

    def transform(self, X: np.ndarray) -> np.ndarray:
        feats = []
        for img in X:
            codes, n_bins = lbp_image(img, self.method)
            feats.append(grid_histogram(codes, n_bins, self.grid))
        return np.asarray(feats, dtype=np.float32)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
