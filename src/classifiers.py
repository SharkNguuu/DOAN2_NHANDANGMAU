"""[TV2] Bộ phân lớp – tự cài đặt.

Rubric 4: k-NN (bắt buộc) + ít nhất 1 bộ khác (ở đây: Logistic Regression softmax, gradient descent).
"""
from __future__ import annotations

import numpy as np


def pairwise_distances(A: np.ndarray, B: np.ndarray,
                       metric: str = "euclidean") -> np.ndarray:
    """Tính ma trận khoảng cách giữa hai tập vector mà không lặp theo cặp mẫu.

    metric:
      - "euclidean": dùng ||a||^2 + ||b||^2 - 2 a·b (vector hoá, nhớ clip >= 0 rồi sqrt)
      - "cosine":    1 - a·b / (||a|| ||b||)
      - "chi2":      0.5 * sum (a-b)^2 / (a+b+eps) -- histogram LBP
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A và B phải là ma trận 2 chiều")
    if A.shape[1] != B.shape[1]:
        raise ValueError("A và B phải có cùng số đặc trưng")
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError("A và B phải chứa giá trị hữu hạn")

    if metric == "euclidean":
        d2 = (np.sum(A * A, axis=1)[:, None]
              + np.sum(B * B, axis=1)[None, :] - 2.0 * (A @ B.T))
        return np.sqrt(np.maximum(d2, 0.0))
    if metric == "cosine":
        norms_a = np.linalg.norm(A, axis=1)
        norms_b = np.linalg.norm(B, axis=1)
        denom = norms_a[:, None] * norms_b[None, :]
        similarity = np.divide(A @ B.T, denom, out=np.zeros((len(A), len(B))),
                               where=denom > np.finfo(float).eps)
        distances = np.clip(1.0 - similarity, 0.0, 2.0)
        # Hai vector zero được xem là trùng nhau; chỉ một vector zero có
        # khoảng cách cosine 1, tương tự định nghĩa giới hạn thông dụng.
        both_zero = (norms_a[:, None] <= np.finfo(float).eps) & (norms_b[None, :] <= np.finfo(float).eps)
        distances[both_zero] = 0.0
        return distances
    if metric == "chi2":
        if np.any(A < 0) or np.any(B < 0):
            raise ValueError("chi2 chỉ được định nghĩa cho histogram không âm")
        n_pairs = max(len(A) * len(B), 1)
        chunk_size = max(1, min(A.shape[1], 50_000_000 // n_pairs))
        distances = np.zeros((len(A), len(B)), dtype=np.float64)
        eps = 1e-12
        for start in range(0, A.shape[1], chunk_size):
            stop = min(start + chunk_size, A.shape[1])
            a = A[:, None, start:stop]
            b = B[None, :, start:stop]
            numerator = a - b
            np.square(numerator, out=numerator)
            denominator = a + b
            denominator += eps
            np.divide(numerator, denominator, out=numerator)
            distances += 0.5 * np.sum(numerator, axis=2)
        return distances
    raise ValueError("metric phải là 'euclidean', 'cosine' hoặc 'chi2'")


class KNNClassifier:
    """k-nearest neighbors với bỏ phiếu đồng đều hoặc nghịch đảo khoảng cách."""

    def __init__(self, k: int = 1, metric: str = "euclidean",
                 weights: str = "uniform") -> None:
        self.k = k
        self.metric = metric
        self.weights = weights

    def fit(self, X: np.ndarray, y: np.ndarray) -> KNNClassifier:
        """Lưu mẫu huấn luyện và mã hóa lớp theo thứ tự xác định."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(X) == 0:
            raise ValueError("X phải là (n_samples, n_features), y phải cùng số mẫu và không rỗng")
        if not np.isfinite(X).all():
            raise ValueError("X phải chứa giá trị hữu hạn")
        if isinstance(self.k, (bool, np.bool_)) or not isinstance(self.k, (int, np.integer)) or self.k < 1:
            raise ValueError("k phải là số nguyên dương")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("weights phải là 'uniform' hoặc 'distance'")
        if self.metric not in ("euclidean", "cosine", "chi2"):
            raise ValueError("metric phải là 'euclidean', 'cosine' hoặc 'chi2'")
        self.classes_, self._y_encoded_ = np.unique(y, return_inverse=True)
        self.X_ = X.copy()
        self.y_ = y.copy()
        self.n_features_in_ = X.shape[1]
        return self

    def _neighbors(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X phải có shape (n_samples, {self.n_features_in_})")
        distances = pairwise_distances(X, self.X_, self.metric)
        k = min(int(self.k), len(self.X_))
        # Phụ khóa theo chỉ số lớp và chỉ số mẫu để thứ tự lân cận cũng ổn định
        # khi có khoảng cách bằng nhau.
        sample_ids = np.broadcast_to(np.arange(len(self.X_)), distances.shape)
        class_ids = np.broadcast_to(self._y_encoded_, distances.shape)
        order = np.lexsort((sample_ids, class_ids, distances), axis=1)[:, :k]
        neighbor_distances = np.take_along_axis(distances, order, axis=1)
        neighbor_classes = self._y_encoded_[order]
        if self.weights == "uniform":
            weights = np.ones_like(neighbor_distances)
        else:
            zero = neighbor_distances <= np.finfo(float).eps
            has_zero = zero.any(axis=1, keepdims=True)
            weights = np.where(has_zero, zero.astype(float), 1.0 / np.maximum(neighbor_distances, 1e-12))
        return neighbor_distances, neighbor_classes, weights

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Trả xác suất phiếu trên mỗi lớp theo thứ tự ``classes_``."""
        _, neighbor_classes, weights = self._neighbors(X)
        one_hot = np.eye(len(self.classes_), dtype=np.float64)[neighbor_classes]
        scores = np.sum(one_hot * weights[:, :, None], axis=1)
        totals = scores.sum(axis=1, keepdims=True)
        return np.divide(scores, totals, out=np.zeros_like(scores), where=totals > 0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán lớp; hòa phiếu được phá bằng tổng khoảng cách rồi nhãn nhỏ nhất."""
        neighbor_distances, neighbor_classes, weights = self._neighbors(X)
        one_hot = np.eye(len(self.classes_), dtype=np.float64)[neighbor_classes]
        votes = np.sum(one_hot * weights[:, :, None], axis=1)
        distance_sums = np.sum(one_hot * neighbor_distances[:, :, None], axis=1)
        predictions = np.empty(len(neighbor_classes), dtype=np.intp)
        for i, row in enumerate(votes):
            tied = np.flatnonzero(np.isclose(row, row.max(), rtol=1e-12, atol=1e-15))
            if len(tied) > 1:
                best_distance = distance_sums[i, tied].min()
                tied = tied[np.isclose(distance_sums[i, tied], best_distance,
                                       rtol=1e-12, atol=1e-15)]
            predictions[i] = tied[0]  # classes_ is sorted by np.unique
        return self.classes_[predictions]


class SoftmaxRegression:
    """Hồi quy softmax đa lớp bằng gradient descent toàn phần hoặc mini-batch.

    Loss = cross-entropy trung bình + (l2/2) * ||W||^2
    Gradient: dW = X^T (P - Y_onehot) / N + l2 * W ; db = mean(P - Y_onehot)
    Nên chuẩn hoá đặc trưng (z-score) trước khi huấn luyện; lưu loss_history_ để vẽ.
    """

    def __init__(self, lr: float = 0.1, n_iter: int = 500, l2: float = 1e-4,
                 batch_size: int | None = None, random_state: int = 0) -> None:
        self.lr = lr
        self.n_iter = n_iter
        self.l2 = l2
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> SoftmaxRegression:
        """Huấn luyện mô hình; z-score được ước lượng chỉ từ tập đưa vào ``fit``."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(X) == 0:
            raise ValueError("X phải là (n_samples, n_features), y phải cùng số mẫu và không rỗng")
        if not np.isfinite(X).all():
            raise ValueError("X phải chứa giá trị hữu hạn")
        if self.lr <= 0 or not np.isfinite(self.lr):
            raise ValueError("lr phải là số hữu hạn dương")
        if isinstance(self.n_iter, (bool, np.bool_)) or not isinstance(
                self.n_iter, (int, np.integer)) or self.n_iter < 1:
            raise ValueError("n_iter phải là số nguyên dương")
        if self.l2 < 0 or not np.isfinite(self.l2):
            raise ValueError("l2 phải là số hữu hạn không âm")
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("SoftmaxRegression cần ít nhất hai lớp")
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        X_scaled = (X - self.mean_) / self.scale_
        n_samples, n_features = X_scaled.shape
        n_classes = len(self.classes_)
        batch_size = n_samples if self.batch_size is None else self.batch_size
        if isinstance(batch_size, (bool, np.bool_)) or not isinstance(
                batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size phải là số nguyên dương hoặc None")
        batch_size = min(int(batch_size), n_samples)

        self.coef_ = np.zeros((n_features, n_classes), dtype=np.float64)
        self.intercept_ = np.zeros(n_classes, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.loss_history_ = []
        for _ in range(int(self.n_iter)):
            order = rng.permutation(n_samples) if batch_size < n_samples else np.arange(n_samples)
            epoch_loss = 0.0
            seen = 0
            for start in range(0, n_samples, batch_size):
                idx = order[start:start + batch_size]
                loss, grad_W, grad_b = self._loss_and_grad(
                    X_scaled[idx], y_idx[idx], self.coef_, self.intercept_, self.l2
                )
                size = len(idx)
                epoch_loss += loss * size
                seen += size
                self.coef_ -= self.lr * grad_W
                self.intercept_ -= self.lr * grad_b
            self.loss_history_.append(float(epoch_loss / seen))
        self.n_features_in_ = n_features
        self.n_iter_ = int(self.n_iter)
        return self

    @staticmethod
    def _loss_and_grad(X: np.ndarray, y_idx: np.ndarray, W: np.ndarray,
                       b: np.ndarray, l2: float) -> tuple[float, np.ndarray, np.ndarray]:
        """Cross-entropy trung bình + L2 và gradient (bias không regularize)."""
        n_samples = len(X)
        logits = X @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        log_normalizer = np.log(exp_logits.sum(axis=1))
        probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = np.mean(log_normalizer - logits[np.arange(n_samples), y_idx])
        loss += 0.5 * l2 * float(np.sum(W * W))
        residual = probabilities.copy()
        residual[np.arange(n_samples), y_idx] -= 1.0
        grad_W = (X.T @ residual) / n_samples + l2 * W
        grad_b = residual.mean(axis=0)
        return float(loss), grad_W, grad_b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Tính xác suất hậu nghiệm ổn định số học cho từng lớp."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X phải có shape (n_samples, {self.n_features_in_})")
        X_scaled = (X - self.mean_) / self.scale_
        logits = X_scaled @ self.coef_ + self.intercept_
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
