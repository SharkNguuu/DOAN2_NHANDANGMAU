"""[TV2] Ghép đặc trưng + bộ phân lớp, chạy cross-validation.

4 luồng đặc trưng bắt buộc: (i) LBP, (ii) PCA, (iii) LDA, (iv) LBP + PCA; mỗi luồng × ≥ 2 bộ phân lớp.
Phần khung này đã chạy được; chỉ cần các lớp trong lbp.py / pca_lda.py / classifiers.py được cài xong.
"""
from __future__ import annotations

import time

import numpy as np

from .data import flatten, stratified_kfold
from .metrics import classification_summary, confusion_matrix


class Pipeline:
    """Chuỗi các bước: bước cuối có predict, các bước trước có fit/transform."""

    def __init__(self, steps: list):
        self.steps = steps

    def fit(self, X, y):
        Z = X
        for step in self.steps[:-1]:
            Z = step.fit(Z, y).transform(Z)
        self.steps[-1].fit(Z, y)
        return self

    def transform(self, X):
        Z = X
        for step in self.steps[:-1]:
            Z = step.transform(Z)
        return Z

    def predict(self, X):
        return self.steps[-1].predict(self.transform(X))


class Flatten:
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return flatten(X) if X.ndim > 2 else X


class StandardScaler:
    """z-score theo cột (tiện ích, không phải phương pháp lõi của đồ án)."""

    def fit(self, X, y=None):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


class PCAForLDA:
    """PCA trước Fisherfaces, tối đa 100 chiều và tự co theo hạng train fold."""

    def __init__(self, n_components: int = 100):
        if isinstance(n_components, (bool, np.bool_)) or not isinstance(
                n_components, (int, np.integer)) or n_components < 1:
            raise ValueError("n_components phải là số nguyên dương")
        self.n_components = int(n_components)

    def fit(self, X, y=None):
        from .pca_lda import PCA

        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or not len(X):
            raise ValueError("X phải là ma trận mẫu 2 chiều không rỗng")
        if y is None:
            raise ValueError("PCAForLDA cần nhãn train để xác định hạng within-class")
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y phải có một nhãn cho mỗi mẫu trong X")
        max_rank = min(X.shape[1], len(X) - len(np.unique(y)))
        if max_rank < 1:
            raise ValueError("PCA trước LDA cần có ít nhất một chiều khả dụng")
        self.pca_ = PCA(min(self.n_components, max_rank)).fit(X)
        self.n_components_ = self.pca_.n_components_
        self.n_features_in_ = self.pca_.n_features_in_
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X phải có shape (n_samples, {self.n_features_in_})")
        return self.pca_.transform(X)


def make_pipeline(feature: str, classifier, pca_dim=None, lda_dim=None,
                  lbp_method: str = "uniform", lbp_grid=(7, 7)) -> Pipeline:
    """Ghép đặc trưng và classifier.

    Với ``feature="lda"``, mặc định PCA tiền xử lý Fisherfaces giữ tối đa
    100 chiều (tự co theo hạng train fold); có thể truyền ``pca_dim`` để chọn khác.
    """
    from .lbp import LBPExtractor
    from .pca_lda import LDA, PCA

    if feature == "lbp":
        steps = [LBPExtractor(lbp_method, lbp_grid)]
    elif feature == "pca":
        steps = [Flatten(), PCA(pca_dim)]
    elif feature == "lda":
        steps = [Flatten()]
        pca = PCAForLDA(100) if pca_dim is None else PCA(pca_dim)
        steps.extend([pca, LDA(lda_dim, pca_first=False)])
    elif feature == "lbp+pca":
        steps = [LBPExtractor(lbp_method, lbp_grid), PCA(pca_dim)]
    else:
        raise ValueError(f"feature không hợp lệ: {feature}")
    return Pipeline(steps + [classifier])


def cross_validate(build_pipeline, X, y, n_splits: int = 5, random_state: int = 0) -> dict:
    """build_pipeline: hàm không tham số trả về Pipeline MỚI (tránh rò rỉ giữa các fold).

    Trả về dict: trung bình/độ lệch chuẩn các độ đo, confusion matrix cộng dồn, thời gian.
    """
    rows, cm_total = [], None
    labels = np.unique(y)
    t_fit = t_pred = 0.0
    for tr, te in stratified_kfold(y, n_splits, random_state):
        pipe = build_pipeline()
        t0 = time.perf_counter()
        pipe.fit(X[tr], y[tr])
        t1 = time.perf_counter()
        y_hat = pipe.predict(X[te])
        t2 = time.perf_counter()
        t_fit += t1 - t0
        t_pred += t2 - t1
        rows.append(classification_summary(y[te], y_hat))
        cm = confusion_matrix(y[te], y_hat, labels)
        cm_total = cm if cm_total is None else cm_total + cm
    out = {}
    for key in rows[0]:
        vals = np.array([r[key] for r in rows])
        out[key] = float(vals.mean())
        out[key + "_std"] = float(vals.std())
    out.update(confusion_matrix=cm_total, fit_time=t_fit / n_splits, predict_time=t_pred / n_splits)
    return out
