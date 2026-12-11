"""[CHUNG] Đọc dữ liệu, chia tập và k-fold.

Quy ước: X có shape (N, H, W), dtype float32, giá trị trong [0, 1]; y có shape (N,), dtype int.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXTS = (".pgm", ".png", ".jpg", ".jpeg", ".bmp")
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _read_gray(path: Path, size: tuple[int, int] | None) -> np.ndarray:
    """Đọc 1 ảnh thành mảng xám float32 [0,1]. size = (W, H) nếu cần resize."""
    img = Image.open(path).convert("L")
    if size is not None:
        img = img.resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def load_folder_dataset(root: str | os.PathLike, size: tuple[int, int] | None = None):
    """Đọc tập dữ liệu dạng "mỗi người một thư mục con".

    Trả về X (N, H, W), y (N,), class_names (list[str]).
    Nếu các ảnh khác kích thước thì bắt buộc truyền size=(W, H).
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {root} (xem data/README.md)")

    # Sắp xếp tự nhiên: s1, s2, ..., s10 thay vì s1, s10, s2
    def natural_key(p: Path):
        digits = "".join(c for c in p.name if c.isdigit())
        return (int(digits) if digits else 0, p.name)

    class_dirs = sorted([d for d in root.iterdir() if d.is_dir()], key=natural_key)
    images, labels, names = [], [], []
    for label, d in enumerate(class_dirs):
        files = sorted([f for f in d.iterdir() if f.suffix.lower() in IMG_EXTS], key=natural_key)
        if not files:
            continue
        names.append(d.name)
        for f in files:
            images.append(_read_gray(f, size))
            labels.append(len(names) - 1)

    if not images:
        raise ValueError(f"Không có ảnh nào trong {root}")
    shapes = {im.shape for im in images}
    if len(shapes) > 1:
        raise ValueError(f"Ảnh có nhiều kích thước {shapes}; hãy truyền size=(W, H)")
    return np.stack(images), np.asarray(labels, dtype=int), names


def load_orl(root: str | os.PathLike | None = None, size: tuple[int, int] | None = None):
    """Đọc ORL/AT&T (40 người × 10 ảnh, 92×112). Trả về X, y, class_names."""
    root = Path(root) if root is not None else PROJECT_ROOT / "data" / "raw" / "orl"
    return load_folder_dataset(root, size=size)


def load_olivetti(data_home: str | os.PathLike | None = None):
    """Olivetti faces = bản 64×64 của chính tập ORL/AT&T (40 người × 10 ảnh), đã căn giữa sẵn.

    Dùng sklearn.datasets chỉ để TẢI dữ liệu (~4 MB, lưu vào data/raw/), không dùng cho phần lõi.
    Trả về X (400, 64, 64) float32 [0,1], y, class_names.
    """
    from sklearn.datasets import fetch_olivetti_faces
    home = Path(data_home) if data_home is not None else PROJECT_ROOT / "data" / "raw"
    d = fetch_olivetti_faces(data_home=str(home), shuffle=False)
    names = [f"s{i + 1}" for i in range(int(d.target.max()) + 1)]
    return d.images.astype(np.float32), d.target.astype(int), names


def load_lfw(data_home: str | os.PathLike | None = None, min_faces_per_person: int = 20,
             max_per_person: int | None = 50, resize: float = 0.5, random_state: int = 0):
    """LFW (Labeled Faces in the Wild), tập nhỏ: ảnh người nổi tiếng chụp ngoài đời.

    Dùng sklearn.datasets chỉ để TẢI dữ liệu (bản funneled, khoảng 200 MB, lưu vào data/raw/),
    không dùng cho phần lõi. Ảnh được cắt quanh mặt theo mặc định của sklearn rồi thu nhỏ
    theo `resize` (0.5 -> 62x47).
    - min_faces_per_person: chỉ giữ người có ít nhất bấy nhiêu ảnh (20 -> 62 người).
    - max_per_person: lấy ngẫu nhiên tối đa bấy nhiêu ảnh mỗi người (seed cố định) để các lớp
      không quá lệch (bản gốc có người tới 530 ảnh). None = giữ tất cả.
    Trả về X (N, H, W) float32 [0,1], y, class_names.
    """
    from sklearn.datasets import fetch_lfw_people
    home = Path(data_home) if data_home is not None else PROJECT_ROOT / "data" / "raw"
    d = fetch_lfw_people(data_home=str(home), min_faces_per_person=min_faces_per_person,
                         resize=resize, color=False, funneled=True)
    X = d.images.astype(np.float32)
    if X.max() > 1.0:          # tuỳ phiên bản sklearn, ảnh có thể ở thang 0-255
        X /= 255.0
    y = d.target.astype(int)
    if max_per_person is not None:
        rng = np.random.default_rng(random_state)
        keep = np.concatenate([np.sort(rng.permutation(np.flatnonzero(y == c))[:max_per_person])
                               for c in np.unique(y)])
        X, y = X[keep], y[keep]
    names = [str(n) for n in d.target_names]
    return X, y, names


def load_dataset(name: str = "orl"):
    """Tiện ích chọn tập dữ liệu theo tên: "orl" | "olivetti" | "lfw" | "synthetic"."""
    if name == "orl":
        return load_orl()
    if name == "olivetti":
        return load_olivetti()
    if name == "lfw":
        return load_lfw()
    if name == "synthetic":
        return make_synthetic_faces(n_classes=20, n_per_class=10, shape=(64, 56))
    raise ValueError(f"Tập dữ liệu không hỗ trợ: {name}")


def make_synthetic_faces(n_classes: int = 10, n_per_class: int = 10,
                         shape: tuple[int, int] = (56, 46), noise: float = 0.08,
                         random_state: int = 0):
    """Sinh tập ảnh giả để chạy thử khi chưa có dữ liệu thật.

    Mỗi lớp là một mẫu (template) trơn ngẫu nhiên; mỗi ảnh = template dịch nhẹ + đổi sáng + nhiễu.
    Trả về X (N, H, W), y (N,), class_names.
    """
    rng = np.random.default_rng(random_state)
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    X, y = [], []
    for c in range(n_classes):
        tpl = np.zeros(shape)
        for _ in range(6):  # tổng các "đốm" Gauss
            cy, cx = rng.uniform(0, H), rng.uniform(0, W)
            s = rng.uniform(3, 10)
            tpl += rng.uniform(-1, 1) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
        tpl = (tpl - tpl.min()) / (np.ptp(tpl) + 1e-8)
        for _ in range(n_per_class):
            img = np.roll(tpl, shift=(rng.integers(-2, 3), rng.integers(-2, 3)), axis=(0, 1))
            img = img * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1)
            img = img + rng.normal(0, noise, shape)
            X.append(np.clip(img, 0, 1))
            y.append(c)
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=int), [f"p{c}" for c in range(n_classes)]


def train_test_split_stratified(X: np.ndarray, y: np.ndarray, test_size: float = 0.3,
                                random_state: int = 0):
    """Chia tập theo tỉ lệ, giữ cân bằng số mẫu mỗi lớp. Trả về X_tr, X_te, y_tr, y_te."""
    rng = np.random.default_rng(random_state)
    tr_idx, te_idx = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        n_te = max(1, int(round(len(idx) * test_size)))
        te_idx.extend(idx[:n_te])
        tr_idx.extend(idx[n_te:])
    tr_idx, te_idx = np.sort(tr_idx), np.sort(te_idx)
    return X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]


def stratified_kfold(y: np.ndarray, n_splits: int = 5, random_state: int = 0):
    """Sinh (train_idx, test_idx) cho k-fold phân tầng: mỗi fold có tỉ lệ lớp như nhau."""
    rng = np.random.default_rng(random_state)
    folds = [[] for _ in range(n_splits)]
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        for i, chunk in enumerate(np.array_split(idx, n_splits)):
            folds[i].extend(chunk)
    all_idx = np.arange(len(y))
    for k in range(n_splits):
        te = np.sort(np.asarray(folds[k], dtype=int))
        tr = np.setdiff1d(all_idx, te)
        yield tr, te


def flatten(X: np.ndarray) -> np.ndarray:
    """(N, H, W) -> (N, H*W)."""
    return X.reshape(len(X), -1)
