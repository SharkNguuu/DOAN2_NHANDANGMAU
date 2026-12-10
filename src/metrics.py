"""[CHUNG] Độ đo cho bài toán phân lớp (tự cài đặt bằng NumPy).

Độ đo phân cụm (silhouette, Rand Index, purity) nằm ở src/clustering.py (TV3).
"""
from __future__ import annotations

import numpy as np


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """cm[i, j] = số mẫu có nhãn thật labels[i] được dự đoán là labels[j]."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    pos = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in pos and p in pos:
            cm[pos[t], pos[p]] += 1
    return cm


def precision_recall_f1(y_true, y_pred, labels=None):
    """Precision, recall, F1 trung bình macro. Lớp có mẫu số 0 được tính là 0 (như sklearn zero_division=0)."""
    cm = confusion_matrix(y_true, y_pred, labels)
    tp = np.diag(cm).astype(float)
    pred_pos = cm.sum(axis=0).astype(float)
    true_pos = cm.sum(axis=1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(pred_pos > 0, tp / pred_pos, 0.0)
        rec = np.where(true_pos > 0, tp / true_pos, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return float(prec.mean()), float(rec.mean()), float(f1.mean())


def f1_macro(y_true, y_pred, labels=None) -> float:
    return precision_recall_f1(y_true, y_pred, labels)[2]


def classification_summary(y_true, y_pred) -> dict:
    p, r, f = precision_recall_f1(y_true, y_pred)
    return {"accuracy": accuracy(y_true, y_pred), "precision_macro": p,
            "recall_macro": r, "f1_macro": f}
