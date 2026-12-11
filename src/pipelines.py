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


def make_pipeline(feature: str, classifier, pca_dim=None, lda_dim=None,
                  lbp_method: str = "uniform", lbp_grid=(7, 7)) -> Pipeline:
    """Ghép đặc trưng và classifier.

    Với ``feature="lda"``, ``pca_dim`` là số chiều PCA tiền xử lý Fisherfaces;
    nếu bỏ qua, LDA dùng hành vi mặc định PCA xuống N-C chiều.
    """
    from .lbp import LBPExtractor
    from .pca_lda import LDA, PCA

    if feature == "lbp":
        steps = [LBPExtractor(lbp_method, lbp_grid)]
    elif feature == "pca":
        steps = [Flatten(), PCA(pca_dim)]
    elif feature == "lda":
        steps = [Flatten()]
        if pca_dim is None:
            steps.append(LDA(lda_dim))
        else:
            steps.extend([PCA(pca_dim), LDA(lda_dim, pca_first=False)])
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
