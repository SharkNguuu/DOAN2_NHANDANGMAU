"""[TV2] Bộ phân lớp – tự cài đặt.

Rubric 4: k-NN (bắt buộc) + ít nhất 1 bộ khác (ở đây: Logistic Regression softmax, gradient descent).
"""
from __future__ import annotations

import numpy as np


def pairwise_distances(A: np.ndarray, B: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """TODO(TV2): ma trận khoảng cách (len(A), len(B)).

    metric:
      - "euclidean": dùng ||a||^2 + ||b||^2 - 2 a·b (vector hoá, nhớ clip >= 0 rồi sqrt)
      - "cosine":    1 - a·b / (||a|| ||b||)
      - "chi2":      sum (a-b)^2 / (a+b+eps)  -- phù hợp nhất cho histogram LBP
    """
    raise NotImplementedError("TV2: cài đặt pairwise_distances")


class KNNClassifier:
    """TODO(TV2): k-NN, bỏ phiếu đa số (hoà -> chọn lớp có tổng khoảng cách nhỏ hơn hoặc nhãn nhỏ nhất)."""

    def __init__(self, k: int = 1, metric: str = "euclidean"):
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        raise NotImplementedError("TV2: cài đặt KNNClassifier.fit")

    def predict(self, X):
        raise NotImplementedError("TV2: cài đặt KNNClassifier.predict")


class SoftmaxRegression:
    """TODO(TV2): Logistic Regression đa lớp (softmax), huấn luyện bằng (mini-batch) gradient descent.

    Loss = cross-entropy trung bình + (l2/2) * ||W||^2
    Gradient: dW = X^T (P - Y_onehot) / N + l2 * W ; db = mean(P - Y_onehot)
    Nên chuẩn hoá đặc trưng (z-score) trước khi huấn luyện; lưu loss_history_ để vẽ.
    """

    def __init__(self, lr: float = 0.1, n_iter: int = 500, l2: float = 1e-4,
                 batch_size: int | None = None, random_state: int = 0):
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        raise NotImplementedError("TV2: cài đặt SoftmaxRegression.fit")

    def predict_proba(self, X):
        raise NotImplementedError("TV2: cài đặt SoftmaxRegression.predict_proba")

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
