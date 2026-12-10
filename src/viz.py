"""[CHUNG] Hàm vẽ dùng chung. Mọi hàm nhận save=đường dẫn để lưu hình vào outputs/."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _finish(fig, save):
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def show_images(images, titles=None, ncols: int = 8, cmap: str = "gray",
                figsize_per: float = 1.4, suptitle: str | None = None, save=None):
    """Vẽ lưới ảnh (ví dụ: ảnh mẫu, eigenfaces, fisherfaces, ảnh LBP)."""
    images = list(images)
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * figsize_per, nrows * figsize_per * 1.2))
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < n:
            ax.imshow(images[i], cmap=cmap)
            if titles is not None:
                ax.set_title(str(titles[i]), fontsize=8)
    if suptitle:
        fig.suptitle(suptitle)
    return _finish(fig, save)


def plot_confusion_matrix(cm: np.ndarray, labels=None, normalize: bool = False,
                          title: str = "Confusion matrix", annotate: bool | None = None, save=None):
    cm = np.asarray(cm, dtype=float)
    if normalize:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(cm)
    annotate = (n <= 15) if annotate is None else annotate
    fig, ax = plt.subplots(figsize=(max(4, n * 0.25 + 2), max(4, n * 0.25 + 2)))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xlabel("Dự đoán")
    ax.set_ylabel("Thật")
    ax.set_title(title)
    if labels is not None and n <= 40:
        ax.set_xticks(range(n), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(n), labels, fontsize=6)
    if annotate:
        fmt = "{:.2f}" if normalize else "{:.0f}"
        for i in range(n):
            for j in range(n):
                ax.text(j, i, fmt.format(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    return _finish(fig, save)


def plot_curves(x, curves: dict, xlabel: str, ylabel: str, title: str = "",
                logx: bool = False, save=None):
    """Vẽ nhiều đường trên cùng trục: curves = {"tên": [giá trị theo x], ...}.

    Dùng cho khảo sát siêu tham số (số chiều PCA/LDA, kích thước lưới LBP, ...).
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, ys in curves.items():
        ax.plot(x, ys, marker="o", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logx:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    return _finish(fig, save)


def scatter_2d(Z: np.ndarray, labels, title: str = "", save=None):
    """Vẽ điểm 2D tô màu theo nhãn (dùng cho t-SNE / PCA 2D / kết quả phân cụm)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab20", s=12)
    ax.set_title(title)
    fig.colorbar(sc, ax=ax)
    return _finish(fig, save)
