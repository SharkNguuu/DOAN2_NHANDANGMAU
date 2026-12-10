"""[TV1] Local Binary Patterns – tự cài đặt bằng NumPy.

Rubric 2 (1.5đ): LBP cơ bản + biến thể (uniform, rotation-invariant, riu2, LBP tròn (P, R)),
histogram theo lưới ô (Ahonen et al., 2006).

Quy ước 8 lân cận (bán kính 1), đánh số theo chiều kim đồng hồ bắt đầu từ góc trên-trái:
    bit:  0 1 2
          7 c 3
          6 5 4
code = sum_{p} s(g_p - g_c) * 2^p, với s(x) = 1 nếu x >= 0.

LBP tròn (P, R) (Ojala et al., 2002): P điểm cách đều trên đường tròn bán kính R, cùng thứ tự
(bắt đầu ở góc 135° – trên-trái – và đi theo chiều kim đồng hồ), giá trị lấy bằng nội suy song tuyến.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

# Độ lệch (dy, dx) của 8 lân cận theo thứ tự bit ở trên
NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]

METHODS = ("basic", "uniform", "ri", "riu2")


# ------------------------------- Ảnh mã LBP -------------------------------

def lbp_basic(img: np.ndarray) -> np.ndarray:
    """LBP cơ bản 3×3 -> ảnh mã (H-2, W-2), giá trị 0..255 (vector hoá, không lặp từng điểm ảnh)."""
    img = np.asarray(img, dtype=np.float64)
    H, W = img.shape
    center = img[1:-1, 1:-1]
    codes = np.zeros(center.shape, dtype=np.int64)
    for p, (dy, dx) in enumerate(NEIGHBORS):
        neighbor = img[1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]
        codes |= (neighbor >= center).astype(np.int64) << p
    return codes


def lbp_circular(img: np.ndarray, P: int = 8, R: float = 1.0) -> np.ndarray:
    """LBP tròn (P, R) với nội suy song tuyến -> ảnh mã (H-2m, W-2m), m = ceil(R)."""
    if not 1 <= P <= 16:
        raise ValueError("P phải trong [1, 16] (bảng tra có 2^P phần tử)")
    img = np.asarray(img, dtype=np.float64)
    H, W = img.shape
    m = int(np.ceil(R))
    center = img[m:H - m, m:W - m]
    yy, xx = np.mgrid[m:H - m, m:W - m].astype(np.float64)
    codes = np.zeros(center.shape, dtype=np.int64)
    for p in range(P):
        theta = 3 * np.pi / 4 - 2 * np.pi * p / P
        dy, dx = round(-R * np.sin(theta), 10), round(R * np.cos(theta), 10)
        y, x = yy + dy, xx + dx
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = y - y0, x - x0
        y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
        v = ((1 - fy) * (1 - fx) * img[y0, x0] + (1 - fy) * fx * img[y0, x1]
             + fy * (1 - fx) * img[y1, x0] + fy * fx * img[y1, x1])
        codes |= (v >= center - 1e-12).astype(np.int64) << p
    return codes


# ------------------------------- Bảng tra -------------------------------

def _transitions(code: int, P: int) -> int:
    """Số lần chuyển 0↔1 khi đi vòng tròn qua P bit (độ đo U)."""
    bits = [(code >> i) & 1 for i in range(P)]
    return sum(bits[i] != bits[(i + 1) % P] for i in range(P))


def _min_rotation(code: int, P: int) -> int:
    mask = (1 << P) - 1
    return min(((code >> i) | (code << (P - i))) & mask for i in range(P))


@lru_cache(maxsize=None)
def build_uniform_lut(P: int = 8) -> np.ndarray:
    """Mã uniform (U ≤ 2) -> chỉ số 0..P(P-1)+1 theo thứ tự tăng của mã; mã không uniform -> bin cuối.

    Với P = 8: 58 mã uniform + 1 bin chung = 59 bin.
    """
    n = 1 << P
    uniform = [c for c in range(n) if _transitions(c, P) <= 2]
    lut = np.full(n, len(uniform), dtype=np.int64)
    lut[uniform] = np.arange(len(uniform))
    lut.setflags(write=False)
    return lut


@lru_cache(maxsize=None)
def build_rotation_invariant_lut(P: int = 8) -> np.ndarray:
    """LBP^ri: mã -> min trên mọi phép xoay vòng bit, rồi đánh lại chỉ số liên tiếp. P = 8: 36 bin."""
    mins = np.array([_min_rotation(c, P) for c in range(1 << P)])
    _, lut = np.unique(mins, return_inverse=True)
    lut = lut.astype(np.int64)
    lut.setflags(write=False)
    return lut


@lru_cache(maxsize=None)
def build_riu2_lut(P: int = 8) -> np.ndarray:
    """LBP^riu2: mã uniform -> số bit 1 (0..P); không uniform -> P+1. Tổng P+2 bin (P = 8: 10 bin)."""
    lut = np.array([bin(c).count("1") if _transitions(c, P) <= 2 else P + 1
                    for c in range(1 << P)], dtype=np.int64)
    lut.setflags(write=False)
    return lut


def lbp_image(img: np.ndarray, method: str = "uniform", P: int = 8, R: float = 1.0):
    """Trả về (ảnh mã đã ánh xạ, số bin). method ∈ {"basic", "uniform", "ri", "riu2"}.

    P = 8, R = 1 dùng lưới vuông 3×3 (lbp_basic); trường hợp khác dùng LBP tròn có nội suy.
    """
    codes = lbp_basic(img) if (P == 8 and R == 1) else lbp_circular(img, P, R)
    if method == "basic":
        return codes, 1 << P
    if method == "uniform":
        lut = build_uniform_lut(P)
    elif method == "ri":
        lut = build_rotation_invariant_lut(P)
    elif method == "riu2":
        lut = build_riu2_lut(P)
    else:
        raise ValueError(f"method không hợp lệ: {method} (chọn trong {METHODS})")
    return lut[codes], int(lut.max()) + 1


# ------------------------------- Histogram lưới -------------------------------

def grid_histogram(codes: np.ndarray, n_bins: int, grid: tuple[int, int] = (7, 7),
                   normalize: bool = True) -> np.ndarray:
    """Chia ảnh mã thành grid = (rows, cols) ô gần đều nhau, histogram n_bins mỗi ô
    (chuẩn hoá L1 nếu normalize), nối lại -> vector dài rows * cols * n_bins.
    """
    rows, cols = grid
    H, W = codes.shape
    if rows > H or cols > W:
        raise ValueError(f"Lưới {grid} lớn hơn ảnh mã {codes.shape}")
    ys = np.linspace(0, H, rows + 1).round().astype(int)
    xs = np.linspace(0, W, cols + 1).round().astype(int)
    feats = np.empty((rows, cols, n_bins), dtype=np.float64)
    for i in range(rows):
        for j in range(cols):
            cell = codes[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].ravel()
            h = np.bincount(cell, minlength=n_bins).astype(np.float64)
            feats[i, j] = h / max(h.sum(), 1.0) if normalize else h
    return feats.ravel()


class LBPExtractor:
    """Bộ trích đặc trưng LBP theo giao diện chung: fit / transform / fit_transform.

    X: (N, H, W) -> (N, grid[0] * grid[1] * n_bins)
    """

    def __init__(self, method: str = "uniform", grid: tuple[int, int] = (7, 7),
                 P: int = 8, R: float = 1.0):
        self.method = method
        self.grid = tuple(grid)
        self.P = P
        self.R = R

    def fit(self, X, y=None):
        return self  # LBP không cần học

    def transform(self, X: np.ndarray) -> np.ndarray:
        feats = []
        for img in X:
            codes, n_bins = lbp_image(img, self.method, self.P, self.R)
            feats.append(grid_histogram(codes, n_bins, self.grid))
        return np.asarray(feats, dtype=np.float32)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def __repr__(self):
        return f"LBPExtractor(method={self.method!r}, grid={self.grid}, P={self.P}, R={self.R})"
