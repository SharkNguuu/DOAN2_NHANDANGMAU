"""Test Kernel PCA (TV3, điểm cộng) – đối chiếu với scikit-learn (so sánh tới dấu)."""
import numpy as np
import pytest
from sklearn.decomposition import KernelPCA as SKKernelPCA, PCA as SKPCA

from src.kernel_pca import KernelPCA


def _data(seed=0, n=60, d=10):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)) @ rng.normal(size=(d, d)), rng.normal(size=(15, d))


@pytest.mark.parametrize("kernel,kw", [("rbf", {"gamma": 0.02}), ("linear", {}),
                                       ("poly", {"gamma": 0.05, "degree": 2, "coef0": 1.0})])
def test_matches_sklearn(kernel, kw):
    X, Xn = _data()
    mine = KernelPCA(5, kernel=kernel, **kw).fit(X)
    ref = SKKernelPCA(5, kernel=kernel, eigen_solver="dense", **kw).fit(X)
    assert np.allclose(mine.eigenvalues_, ref.eigenvalues_, rtol=1e-6)
    assert np.allclose(np.abs(mine.fit_transform(X)), np.abs(ref.transform(X)), atol=1e-6)
    assert np.allclose(np.abs(mine.transform(Xn)), np.abs(ref.transform(Xn)), atol=1e-6)


def test_fit_transform_equals_transform_on_train():
    X, _ = _data(1)
    kp = KernelPCA(4, kernel="rbf", gamma=0.05)
    Z = kp.fit_transform(X)
    assert np.allclose(Z, kp.transform(X), atol=1e-8)


def test_linear_kernel_is_pca():
    X, Xn = _data(2)
    Z = KernelPCA(5, kernel="linear").fit(X).transform(Xn)
    ref = SKPCA(5).fit(X).transform(Xn)
    assert np.allclose(np.abs(Z), np.abs(ref), atol=1e-6)
