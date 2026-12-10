"""Test phần CHUNG (đã cài xong) – đối chiếu với scikit-learn."""
import numpy as np
from sklearn import metrics as skm

from src import data, metrics


def test_synthetic_shapes(faces):
    X, y, names = faces
    assert X.shape == (80, 40, 32) and X.dtype == np.float32
    assert X.min() >= 0 and X.max() <= 1
    assert len(names) == 8 and np.bincount(y).tolist() == [10] * 8


def test_split_stratified(faces):
    X, y, _ = faces
    Xtr, Xte, ytr, yte = data.train_test_split_stratified(X, y, test_size=0.3)
    assert len(Xtr) + len(Xte) == len(X)
    assert np.all(np.bincount(yte) == 3)


def test_kfold_partition(faces):
    _, y, _ = faces
    seen = []
    for tr, te in data.stratified_kfold(y, 5):
        assert len(np.intersect1d(tr, te)) == 0
        assert np.all(np.bincount(y[te]) == 2)
        seen.extend(te)
    assert sorted(seen) == list(range(len(y)))


def test_classification_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    yt = rng.integers(0, 6, 300)
    yp = np.where(rng.random(300) < 0.7, yt, rng.integers(0, 6, 300))
    assert np.isclose(metrics.accuracy(yt, yp), skm.accuracy_score(yt, yp))
    assert np.array_equal(metrics.confusion_matrix(yt, yp), skm.confusion_matrix(yt, yp))
    p, r, f = metrics.precision_recall_f1(yt, yp)
    assert np.isclose(p, skm.precision_score(yt, yp, average="macro", zero_division=0))
    assert np.isclose(r, skm.recall_score(yt, yp, average="macro", zero_division=0))
    assert np.isclose(f, skm.f1_score(yt, yp, average="macro", zero_division=0))


def test_load_folder_dataset(tmp_path):
    from PIL import Image
    for p in range(3):
        d = tmp_path / f"s{p + 1}"
        d.mkdir()
        for i in range(4):
            Image.fromarray(np.full((12, 10), 40 * p, np.uint8)).save(d / f"{i + 1}.pgm")
    X, y, names = data.load_folder_dataset(tmp_path)
    assert X.shape == (12, 12, 10) and names == ["s1", "s2", "s3"]
    assert y.tolist() == [0] * 4 + [1] * 4 + [2] * 4
