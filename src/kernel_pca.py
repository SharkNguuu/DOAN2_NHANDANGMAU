"""[TV3 – điểm cộng] Kernel PCA tự cài đặt bằng NumPy.

Ý tưởng: PCA tuyến tính trong không gian đặc trưng ngầm định φ(x), chỉ cần ma trận nhân (kernel)
K_ij = k(x_i, x_j) mà không cần tính φ.
  1. K = k(X, X);  căn giữa:  Kc = K - 1_N K - K 1_N + 1_N K 1_N  (tương đương trừ trung bình φ)
  2. Giải  Kc a = λ a  (eigh), lấy k trị riêng lớn nhất
  3. Chuẩn hoá a_j / sqrt(λ_j) để thành phần chính trong không gian đặc trưng có độ dài 1
  4. Chiếu mẫu mới x:  z = Kc(x, X) @ (a / sqrt(λ)),  với Kc(x, X) căn giữa theo thống kê của tập huấn luyện.
Giao diện giống PCA: fit / transform / fit_transform.
"""
from __future__ import annotations

import numpy as np


class KernelPCA:
    """kernel ∈ {"linear", "poly", "rbf"}.

    linear: k = x·y
    poly:   k = (gamma x·y + coef0)^degree
    rbf:    k = exp(-gamma ||x - y||^2)
    gamma = None -> 1 / số chiều (giống mặc định của scikit-learn, để đối chiếu).
    """

    def __init__(self, n_components: int | None = None, kernel: str = "rbf", gamma: float | None = None,
                 degree: int = 3, coef0: float = 1.0):
        if kernel not in ("linear", "poly", "rbf"):
            raise ValueError("kernel phải là 'linear', 'poly' hoặc 'rbf'")
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return A @ B.T
        if self.kernel == "poly":
            return (self.gamma_ * (A @ B.T) + self.coef0) ** self.degree
        d2 = (A ** 2).sum(1)[:, None] - 2.0 * A @ B.T + (B ** 2).sum(1)[None, :]
        return np.exp(-self.gamma_ * np.maximum(d2, 0.0))

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        self.gamma_ = self.gamma if self.gamma is not None else 1.0 / d
        K = self._kernel(X, X)
        self.K_fit_rows_ = K.mean(axis=0)                 # trung bình theo cột (K đối xứng nên bằng theo hàng)
        self.K_fit_all_ = float(self.K_fit_rows_.mean())
        Kc = K - self.K_fit_rows_[None, :] - self.K_fit_rows_[:, None] + self.K_fit_all_

        w, V = np.linalg.eigh(Kc)                         # tăng dần
        w, V = w[::-1], V[:, ::-1]                        # giảm dần
        k = n if self.n_components is None else min(self.n_components, n)
        keep = w[:k] > 1e-10 * max(w[0], 1e-300)          # bỏ trị riêng ~ 0 hoặc âm do sai số số học
        w, V = w[:k][keep], V[:, :k][:, keep]
        # quy ước dấu: phần tử có |giá trị| lớn nhất của mỗi vector riêng là dương
        signs = np.sign(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])])
        signs[signs == 0] = 1.0
        V = V * signs

        self.eigenvalues_ = w                              # trị riêng của Kc (cùng quy ước scikit-learn)
        self.alphas_ = V                                   # (N, k)
        self.X_fit_ = X
        return self

    def _center_test_kernel(self, K: np.ndarray) -> np.ndarray:
        return K - K.mean(axis=1, keepdims=True) - self.K_fit_rows_[None, :] + self.K_fit_all_

    def transform(self, X):
        if not hasattr(self, "alphas_"):
            raise RuntimeError("Hãy gọi fit trước khi transform")
        X = np.asarray(X, dtype=np.float64)
        Kc = self._center_test_kernel(self._kernel(X, self.X_fit_))
        return Kc @ (self.alphas_ / np.sqrt(self.eigenvalues_))

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.alphas_ * np.sqrt(self.eigenvalues_)   # tương đương transform(X) trên tập huấn luyện
