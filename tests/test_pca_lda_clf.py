"""Test phần TV2 – kiểm tra tính đúng và đối chiếu với scikit-learn."""
import numpy as np
import pytest
from scipy.spatial.distance import cdist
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


def test_lda_pipeline_accepts_explicit_pre_pca_dimension(faces):
    X, y, _ = faces
    build = lambda: pipelines.make_pipeline(
        "lda", classifiers.KNNClassifier(1), pca_dim=20, lda_dim=5
    )
    result = pipelines.cross_validate(build, X, y, n_splits=5, random_state=0)
    assert 0 <= result["accuracy"] <= 1
    fitted = build().fit(X[:64], y[:64])
    assert fitted.steps[1].n_components_ == 20
    assert fitted.steps[2].pca_first is False


def test_dimension_sweep_exports_lda_embeddings_after_pre_pca(faces):
    from experiments.pca_lda_experiments import run_dimension_sweep

    X, y, _ = faces
    rows, embeddings = run_dimension_sweep(
        X, y, pca_dims=(2, 4), lda_dims=(1, 2), n_splits=2,
        random_state=0, softmax_iterations=2, lda_pca_dim=10,
    )
    assert len(rows) == 8
    assert embeddings["lda_pre_pca_dim"] == 10
    assert embeddings["lda_1"].shape == (len(y), 1)
    assert embeddings["embedding_fit"].item() == "out_of_fold"


def test_default_lda_pipeline_uses_100_pca_and_caps_small_train():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(120, 150))
    y = np.repeat(np.arange(3), 40)
    fitted = pipelines.make_pipeline("lda", classifiers.KNNClassifier(1)).fit(X, y)
    assert isinstance(fitted.steps[1], pipelines.PCAForLDA)
    assert fitted.steps[1].n_components_ == 100
    assert fitted.steps[2].pca_first is False

    small = pipelines.make_pipeline(
        "lda", classifiers.KNNClassifier(1)
    ).fit(X[:20, :30], np.repeat(np.arange(4), 5))
    assert small.steps[1].n_components_ == 16


def test_dimension_sweep_exports_only_out_of_fold_lda_fits(monkeypatch):
    import experiments.pca_lda_experiments as experiments

    rng = np.random.default_rng(20)
    X = rng.normal(size=(40, 12))
    y = np.repeat(np.arange(4), 10)
    fit_sizes = []
    base_lda = experiments.LDA

    class FitSizeRecorder(base_lda):
        def fit(self, X_fit, y_fit):
            fit_sizes.append(len(X_fit))
            return super().fit(X_fit, y_fit)

    monkeypatch.setattr(experiments, "LDA", FitSizeRecorder)
    _, embeddings = experiments.run_dimension_sweep(
        X, y, pca_dims=(2,), lda_dims=(1,), n_splits=2,
        random_state=0, softmax_iterations=1, lda_pca_dim=5,
    )
    assert fit_sizes and all(size == 20 for size in fit_sizes)
    assert embeddings["embedding_fit"].item() == "out_of_fold"
    assert embeddings["lda_1"].shape == (len(y), 1)


def test_clustering_embedding_fits_train_and_projects_only_test(monkeypatch):
    import experiments.pca_lda_experiments as experiments

    rng = np.random.default_rng(21)
    X = rng.normal(size=(40, 12))
    y = np.repeat(np.arange(4), 10)
    fit_sizes = []
    base_lda = experiments.LDA

    class FitSizeRecorder(base_lda):
        def fit(self, X_fit, y_fit):
            fit_sizes.append(len(X_fit))
            return super().fit(X_fit, y_fit)

    monkeypatch.setattr(experiments, "LDA", FitSizeRecorder)
    embeddings = experiments.make_clustering_test_embeddings(
        X, y, n_splits=2, random_state=0, lda_pca_dim=5, lda_dims=(1, 3),
    )

    assert fit_sizes == [20]
    assert embeddings["embedding_fit"].item() == "train_fit_test_projection"
    assert embeddings["labels"].shape == (20,)
    assert embeddings["lda_1"].shape == (20, 1)
    assert embeddings["lda_3"].shape == (20, 3)
    assert not set(embeddings["fit_indices"]) & set(embeddings["sample_indices"])
    np.testing.assert_array_equal(embeddings["labels"], y[embeddings["sample_indices"]])


def test_cross_validate_fits_transformers_on_train_fold_only(faces):
    X, y, _ = faces
    observed_fit_sizes = []

    class FitSizeRecorder:
        def fit(self, X_fold, y_fold=None):
            observed_fit_sizes.append(len(X_fold))
            return self

        def transform(self, X_fold):
            return X_fold

    build = lambda: pipelines.Pipeline([
        FitSizeRecorder(), pipelines.Flatten(), classifiers.KNNClassifier(k=1)
    ])
    result = pipelines.cross_validate(build, X, y, n_splits=5, random_state=0)
    assert observed_fit_sizes == [64] * 5
    assert result["confusion_matrix"].sum() == len(y)


def test_pca_variance_ratio_reconstruction_and_orthogonality():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(12, 7)) @ rng.normal(size=(7, 5))
    full = pca_lda.PCA().fit(X)
    assert np.allclose(full.components_ @ full.components_.T, np.eye(5), atol=1e-10)
    assert np.allclose(full.inverse_transform(full.transform(X)), X, atol=1e-10)
    assert np.isclose(full.explained_variance_ratio_.sum(), 1.0)
    compact = pca_lda.PCA(0.9).fit(X)
    assert compact.explained_variance_ratio_.sum() >= 0.9
    with pytest.raises(ValueError, match="n_components"):
        pca_lda.PCA(6).fit(X)


def test_lda_two_dimensional_classes_separate_and_scatter_is_valid():
    rng = np.random.default_rng(11)
    centers = np.array([[-4.0, 0.0], [0.0, 4.0], [4.0, 0.0]])
    X = np.vstack([center + rng.normal(scale=0.25, size=(12, 2)) for center in centers])
    y = np.repeat(np.arange(3), 12)
    model = pca_lda.LDA().fit(X, y)
    Z = model.transform(X)
    assert Z.shape == (len(X), 2)
    assert model.components_.shape[0] <= len(np.unique(y)) - 1
    assert np.allclose(model.S_W_, model.S_W_.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(model.S_W_) >= -1e-10)
    Zp = (X - model.mean_) @ model.pca_components_.T
    overall_mean = Zp.mean(axis=0)
    sw_ref = np.zeros_like(model.S_W_)
    sb_ref = np.zeros_like(model.S_B_)
    for label in np.unique(y):
        Zc = Zp[y == label]
        class_mean = Zc.mean(axis=0)
        sw_ref += (Zc - class_mean).T @ (Zc - class_mean)
        delta = (class_mean - overall_mean).reshape(-1, 1)
        sb_ref += len(Zc) * (delta @ delta.T)
    assert np.allclose(model.S_W_, sw_ref, atol=1e-10)
    assert np.allclose(model.S_B_, sb_ref, atol=1e-10)
    assert min(np.linalg.norm(Z[y == i].mean(axis=0) - Z[y == j].mean(axis=0))
               for i in range(3) for j in range(i + 1, 3)) > 1.0
    with pytest.raises(ValueError, match="n_components"):
        pca_lda.LDA(n_components=3).fit(X, y)


def test_pairwise_distances_match_scipy():
    rng = np.random.default_rng(12)
    A, B = rng.uniform(0.05, 1.0, (5, 8)), rng.uniform(0.05, 1.0, (4, 8))
    assert np.allclose(classifiers.pairwise_distances(A, B, "cosine"),
                       cdist(A, B, metric="cosine"), atol=1e-12)
    chi2_ref = cdist(A, B, metric=lambda a, b: 0.5 * np.sum((a - b) ** 2 / (a + b + 1e-12)))
    assert np.allclose(classifiers.pairwise_distances(A, B, "chi2"), chi2_ref, atol=1e-12)
    assert np.allclose(classifiers.pairwise_distances(A, B, "euclidean"),
                       cdist(A, B, metric="euclidean"), atol=1e-12)


def test_softmax_gradient_matches_numerical_difference():
    rng = np.random.default_rng(13)
    X = rng.normal(size=(6, 4))
    y = np.array([0, 2, 1, 0, 1, 2])
    W, b, l2, delta = rng.normal(size=(4, 3)), rng.normal(size=3), 0.03, 1e-6
    _, grad_W, grad_b = classifiers.SoftmaxRegression._loss_and_grad(X, y, W, b, l2)

    def loss(weights, bias):
        return classifiers.SoftmaxRegression._loss_and_grad(X, y, weights, bias, l2)[0]

    numeric_W = np.zeros_like(W)
    for index in np.ndindex(W.shape):
        plus, minus = W.copy(), W.copy()
        plus[index] += delta
        minus[index] -= delta
        numeric_W[index] = (loss(plus, b) - loss(minus, b)) / (2 * delta)
    numeric_b = np.zeros_like(b)
    for index in range(len(b)):
        plus, minus = b.copy(), b.copy()
        plus[index] += delta
        minus[index] -= delta
        numeric_b[index] = (loss(W, plus) - loss(W, minus)) / (2 * delta)
    assert np.allclose(grad_W, numeric_W, atol=1e-6, rtol=1e-5)
    assert np.allclose(grad_b, numeric_b, atol=1e-6, rtol=1e-5)


def test_knn_distance_weights_and_deterministic_vote():
    X = np.array([[0.0], [2.0], [10.0]])
    y = np.array([2, 1, 0])
    uniform = classifiers.KNNClassifier(k=2).fit(X, y)
    assert uniform.predict([[1.0]]).tolist() == [1]  # equidistant: sorted class label wins
    weighted = classifiers.KNNClassifier(k=3, weights="distance").fit(X, y)
    assert np.allclose(weighted.predict_proba([[0.0]]), [[0.0, 0.0, 1.0]])
