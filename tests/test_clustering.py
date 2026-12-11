"""Test phần TV3 – đối chiếu với scikit-learn; skipped cho tới khi cài đặt xong."""
import numpy as np
from sklearn import metrics as skm

from conftest import call_or_skip
from src import clustering


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 10, (4, 5))
    y = np.repeat(np.arange(4), 30)
    return centers[y] + rng.normal(0, 1, (120, 5)), y


def test_kmeans_recovers_blobs():
    X, y = _blobs()
    lab = call_or_skip(clustering.KMeans(4, random_state=0).fit_predict, X)
    assert skm.adjusted_rand_score(y, lab) > 0.95


def test_gmm_recovers_blobs():
    X, y = _blobs(1)
    lab = call_or_skip(clustering.GaussianMixture(4, random_state=0).fit_predict, X)
    assert skm.adjusted_rand_score(y, lab) > 0.95


def test_cluster_metrics_match_sklearn():
    X, y = _blobs(2)
    rng = np.random.default_rng(0)
    pred = np.where(rng.random(len(y)) < 0.8, y, rng.integers(0, 4, len(y)))
    assert np.isclose(call_or_skip(clustering.silhouette_score, X, pred), skm.silhouette_score(X, pred))
    assert np.isclose(call_or_skip(clustering.rand_index, y, pred), skm.rand_score(y, pred))
    assert np.isclose(call_or_skip(clustering.adjusted_rand_index, y, pred), skm.adjusted_rand_score(y, pred))
    cm = skm.cluster.contingency_matrix(y, pred)
    assert np.isclose(call_or_skip(clustering.purity, y, pred), cm.max(axis=0).sum() / cm.sum())
