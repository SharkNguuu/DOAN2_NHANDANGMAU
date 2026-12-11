"""Test phần TV2 – đối chiếu với scikit-learn; skipped cho tới khi cài đặt xong."""
import numpy as np
from sklearn.decomposition import PCA as SkPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SkLDA
from sklearn.neighbors import KNeighborsClassifier

from conftest import call_or_skip
from src import classifiers, pca_lda, pipelines
from src.data import flatten, train_test_split_stratified


def test_pca_matches_sklearn(faces):
    X = flatten(faces[0])
    mine = call_or_skip(pca_lda.PCA(10).fit, X)
    ref = SkPCA(10, svd_solver="full").fit(X)
    assert np.allclose(mine.explained_variance_ratio_, ref.explained_variance_ratio_, atol=1e-4)
    # So sánh không gian con (bất biến với dấu)
    assert np.allclose(np.abs(mine.components_ @ ref.components_.T), np.eye(10), atol=1e-3)


def test_lda_separates_classes(faces):
    X, y = flatten(faces[0]), faces[1]
    Z = call_or_skip(pca_lda.LDA(n_components=5).fit_transform, X, y)
    assert Z.shape == (len(X), 5)
    Zr = SkLDA(n_components=5).fit(X, y).transform(X)
    # Cùng số chiều, và 1-NN trên không gian LDA tốt không kém sklearn quá nhiều
    knn = lambda Zs: KNeighborsClassifier(1).fit(Zs[::2], y[::2]).score(Zs[1::2], y[1::2])
    assert knn(Z) >= knn(Zr) - 0.1


def test_knn_matches_sklearn(faces):
    X, y = flatten(faces[0]), faces[1]
    Xtr, Xte, ytr, yte = train_test_split_stratified(X, y)
    mine = call_or_skip(classifiers.KNNClassifier(k=3).fit, Xtr, ytr)
    ref = KNeighborsClassifier(3).fit(Xtr, ytr)
    assert np.mean(mine.predict(Xte) == ref.predict(Xte)) >= 0.95


def test_softmax_learns(faces):
    X, y = flatten(faces[0]), faces[1]
    Xtr, Xte, ytr, yte = train_test_split_stratified(X, y)
    clf = call_or_skip(classifiers.SoftmaxRegression(lr=0.5, n_iter=300).fit, Xtr, ytr)
    assert np.mean(clf.predict(Xte) == yte) > 0.8


def test_cross_validate_runs(faces):
    X, y, _ = faces
    build = lambda: pipelines.make_pipeline("pca", classifiers.KNNClassifier(1), pca_dim=20)
    res = call_or_skip(pipelines.cross_validate, build, X, y, n_splits=5)
    assert 0 <= res["accuracy"] <= 1 and res["confusion_matrix"].sum() == len(y)
