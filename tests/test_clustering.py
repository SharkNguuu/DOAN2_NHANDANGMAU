"""Test phần TV3 – đối chiếu với scikit-learn."""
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


class _FixedInit(clustering.KMeans):
    """K-Means bắt đầu từ các tâm cho trước (để dựng tình huống cụm rỗng)."""

    def __init__(self, centers):
        super().__init__(len(centers), n_init=1)
        self.centers = np.asarray(centers, float)

    def _init_centers(self, X, rng):
        return self.centers.copy()


def test_kmeans_repairs_several_empty_clusters():
    X = np.array([[6, 2], [7, 6], [10, 6], [6, 4], [4, 7]], float)
    km = _FixedInit([[-9, 9], [26, 1], [-27, -17]]).fit(X)             # hai cụm rỗng cùng lúc
    assert len(np.unique(km.labels_)) == 3


def test_kmeans_fixed_point_and_inertia():
    from sklearn.cluster import KMeans as SkKMeans
    X, _ = _blobs(3)
    km = clustering.KMeans(4, random_state=0, tol=0).fit(X)
    for j in range(4):                                                  # tâm = trung bình cụm
        assert np.allclose(km.cluster_centers_[j], X[km.labels_ == j].mean(0))
    assert np.isclose(km.inertia_, ((X - km.cluster_centers_[km.labels_]) ** 2).sum())
    assert np.isclose(km.inertia_, SkKMeans(4, n_init=10, random_state=0).fit(X).inertia_)
