"""[TV2] PCA (Eigenfaces) và LDA (Fisherfaces) – tự cài đặt bằng eigen-decomposition / SVD.

Rubric 3 (1.5đ): cài đúng PCA/LDA; trực quan Eigenfaces/Fisherfaces; khảo sát số chiều.
Đầu vào: X (N, d) – đã làm phẳng (dùng src.data.flatten) hoặc vector đặc trưng LBP.
"""
from __future__ import annotations

import numpy as np


class PCA:
    """TODO(TV2).

    fit:
      - mean_ = trung bình theo cột; Xc = X - mean_
      - Nếu d > N (ảnh mặt): dùng SVD rút gọn của Xc (hoặc mẹo ma trận N×N: eig(Xc Xc^T))
      - components_ (k, d): các vector riêng trực chuẩn, sắp giảm dần theo trị riêng
      - explained_variance_ (k,), explained_variance_ratio_ (k,)
      - Quy ước dấu: đổi dấu sao cho phần tử có |giá trị| lớn nhất của mỗi component là dương
        (để so khớp với sklearn trong test)
    transform: (X - mean_) @ components_.T
    inverse_transform: Z @ components_ + mean_
    n_components: int, hoặc float trong (0,1) = tỉ lệ phương sai giữ lại, hoặc None = min(N, d)
    """

    def __init__(self, n_components=None, whiten: bool = False):
        self.n_components = n_components
        self.whiten = whiten

    def fit(self, X, y=None):
        raise NotImplementedError("TV2: cài đặt PCA.fit")

    def transform(self, X):
        raise NotImplementedError("TV2: cài đặt PCA.transform")

    def inverse_transform(self, Z):
        raise NotImplementedError("TV2: cài đặt PCA.inverse_transform")

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class LDA:
    """TODO(TV2).

    fit(X, y):
      - C lớp, số chiều tối đa = C - 1
      - S_W = sum_c sum_{x in c} (x - m_c)(x - m_c)^T ; S_B = sum_c N_c (m_c - m)(m_c - m)^T
      - Giải bài toán trị riêng tổng quát S_B w = λ S_W w (scipy.linalg.eigh(S_B, S_W + reg*I))
      - Khi d > N - C (ảnh mặt), S_W suy biến -> dùng pca_first=True: PCA xuống N - C chiều trước
        (Fisherfaces chuẩn), sau đó LDA; components_ được chiếu ngược về không gian gốc để vẽ.
      - components_ (k, d), mean_ (d,)
    transform: (X - mean_) @ components_.T
    """

    def __init__(self, n_components=None, pca_first: bool = True, reg: float = 1e-6):
        self.n_components = n_components
        self.pca_first = pca_first
        self.reg = reg

    def fit(self, X, y):
        raise NotImplementedError("TV2: cài đặt LDA.fit")

    def transform(self, X):
        raise NotImplementedError("TV2: cài đặt LDA.transform")

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


def components_as_images(components: np.ndarray, shape: tuple[int, int]) -> list[np.ndarray]:
    """Chuyển các component (k, H*W) thành ảnh (H, W) chuẩn hoá về [0,1] để vẽ Eigenfaces/Fisherfaces."""
    imgs = []
    for c in components:
        im = c.reshape(shape)
        imgs.append((im - im.min()) / (np.ptp(im) + 1e-12))
    return imgs
