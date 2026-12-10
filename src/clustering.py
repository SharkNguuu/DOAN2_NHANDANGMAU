"""[TV3] Phân cụm khuôn mặt (không giám sát) và độ đo – tự cài đặt.

Rubric 5 (1.5đ): ≥ 2 phương pháp (K-Means + GMM), đánh giá bằng silhouette, Rand Index, purity;
khảo sát số chiều PCA/LDA; so sánh trực quan (t-SNE / scatter 2D, ảnh đại diện mỗi cụm).
"""
from __future__ import annotations

import numpy as np


class KMeans:
    """TODO(TV3): K-Means với khởi tạo k-means++, chạy n_init lần, giữ kết quả inertia nhỏ nhất.

    Thuộc tính sau fit: cluster_centers_ (k, d), labels_ (N,), inertia_, n_iter_.
    """

    def __init__(self, n_clusters: int, n_init: int = 10, max_iter: int = 300,
                 tol: float = 1e-4, random_state: int = 0):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y=None):
        raise NotImplementedError("TV3: cài đặt KMeans.fit")

    def predict(self, X):
        raise NotImplementedError("TV3: cài đặt KMeans.predict")

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class GaussianMixture:
    """TODO(TV3): GMM huấn luyện bằng EM, hiệp phương sai "diag" (ổn định với dữ liệu ít mẫu, nhiều chiều).

    - Khởi tạo bằng KMeans
    - E-step: tính log-responsibility bằng log-sum-exp (tránh underflow)
    - M-step: cập nhật weights_, means_, covariances_ (+ reg_covar)
    - Dừng khi log-likelihood tăng < tol. Thuộc tính: labels_, lower_bound_.
    """

    def __init__(self, n_components: int, covariance_type: str = "diag", max_iter: int = 200,
                 tol: float = 1e-4, reg_covar: float = 1e-6, random_state: int = 0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

    def fit(self, X, y=None):
        raise NotImplementedError("TV3: cài đặt GaussianMixture.fit")

    def predict(self, X):
        raise NotImplementedError("TV3: cài đặt GaussianMixture.predict")

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


# ----------------------------- Độ đo phân cụm -----------------------------

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """TODO(TV3): s(i) = (b - a) / max(a, b); a = khoảng cách TB tới cùng cụm, b = min khoảng cách TB tới cụm khác.
    Điểm thuộc cụm 1 phần tử có s = 0. Trả về trung bình.
    """
    raise NotImplementedError("TV3: cài đặt silhouette_score")


def rand_index(labels_true, labels_pred) -> float:
    """TODO(TV3): RI = (TP + TN) / C(N, 2), tính qua bảng tiếp liên (contingency) thay vì duyệt từng cặp."""
    raise NotImplementedError("TV3: cài đặt rand_index")


def adjusted_rand_index(labels_true, labels_pred) -> float:
    """TODO(TV3): ARI (Hubert & Arabie) – khuyến khích báo cáo thêm vì RI bị lệch khi nhiều cụm."""
    raise NotImplementedError("TV3: cài đặt adjusted_rand_index")


def purity(labels_true, labels_pred) -> float:
    """TODO(TV3): purity = (1/N) * sum_k max_j |cụm_k ∩ lớp_j|."""
    raise NotImplementedError("TV3: cài đặt purity")


def clustering_summary(X, labels_true, labels_pred) -> dict:
    return {"silhouette": silhouette_score(X, labels_pred),
            "rand_index": rand_index(labels_true, labels_pred),
            "ari": adjusted_rand_index(labels_true, labels_pred),
            "purity": purity(labels_true, labels_pred)}
