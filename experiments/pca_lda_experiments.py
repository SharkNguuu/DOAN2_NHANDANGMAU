"""Thí nghiệm PCA/LDA có giám sát, có thể tái lập và dùng trong notebook."""
from __future__ import annotations

import numpy as np

from src.classifiers import KNNClassifier, SoftmaxRegression
from src.data import flatten, stratified_kfold, train_test_split_stratified
from src.metrics import accuracy
from src.pca_lda import LDA, PCA
from src.pipelines import cross_validate, make_pipeline


def run_identity_cv(X, y, n_splits: int = 5, random_state: int = 0,
                    softmax_iterations: int = 250, softmax_lr: float = 0.2):
    """Chạy 4 luồng đặc trưng × 2 bộ phân lớp qua CV phân tầng.

    Bộ tiền xử lý được fit trong ``Pipeline.fit`` của từng fold. Softmax tự ước
    lượng z-score trên chính fold train; LBP không có tham số cần học.
    """
    X_shape = np.asarray(X).shape
    n_features = int(np.prod(X_shape[1:])) if len(X_shape) > 2 else X_shape[1]
    folds = list(stratified_kfold(np.asarray(y), n_splits, random_state))
    max_train = min(len(train_idx) for train_idx, _ in folds)
    max_components = min(n_features, max_train - 1)
    feature_configs = {
        "LBP": {"feature": "lbp"},
        "PCA": {"feature": "pca", "pca_dim": min(50, max_components)},
        "LDA": {"feature": "lda"},
        "LBP+PCA": {"feature": "lbp+pca", "pca_dim": min(100, max_train - 1)},
    }
    results = {}
    for feature_name, config in feature_configs.items():
        feature = config["feature"]
        for classifier_name in ("k-NN", "Softmax"):
            if classifier_name == "k-NN":
                metric = "chi2" if feature == "lbp" else "euclidean"
                make_classifier = lambda metric=metric: KNNClassifier(k=1, metric=metric)
            else:
                make_classifier = lambda: SoftmaxRegression(
                    lr=softmax_lr, n_iter=softmax_iterations, l2=1e-4,
                    random_state=random_state,
                )

            def build_pipeline(config=config, make_classifier=make_classifier):
                return make_pipeline(classifier=make_classifier(), **config)

            results[(feature_name, classifier_name)] = cross_validate(
                build_pipeline, X, y, n_splits=n_splits, random_state=random_state
            )
    return results


def run_dimension_sweep(X, y, pca_dims=(5, 10, 20, 30, 50, 75, 100, 150, 200),
                        lda_dims=None, n_splits: int = 5, random_state: int = 0,
                        softmax_iterations: int = 200, softmax_lr: float = 0.2,
                        lda_pca_dim: int = 100):
    """Đánh giá số chiều PCA/LDA; fit mỗi reducer một lần trên train từng fold.

    Trả về ``(records, embeddings)``. ``records`` là danh sách dict theo số
    chiều và mô hình. Mỗi hàng trong ``embeddings`` là tọa độ out-of-fold:
    PCA/LDA được fit riêng trong từng fold rồi transform fold test tương ứng.
    Vì mỗi fold có hệ trục PCA/LDA riêng, không ghép các tọa độ OOF để phân cụm.
    Chỉ dùng ``make_clustering_test_embeddings`` cho phân cụm; script báo cáo
    lưu embedding có chung hệ trục vào ``outputs/clustering_embeddings_test.npz``.
    """
    Xf = flatten(np.asarray(X)) if np.asarray(X).ndim > 2 else np.asarray(X, dtype=float)
    y = np.asarray(y)
    folds = list(stratified_kfold(y, n_splits, random_state))
    if not folds:
        raise ValueError("Không có fold để đánh giá")
    n_classes = len(np.unique(y))
    max_train_samples = min(len(tr) for tr, _ in folds)
    max_pca = min(Xf.shape[1], max_train_samples - 1)
    lda_pca_dim = min(int(lda_pca_dim), max_pca)
    pca_dims = sorted({int(d) for d in pca_dims if 1 <= int(d) <= max_pca})
    if not pca_dims:
        raise ValueError(f"Không có số chiều PCA hợp lệ; giới hạn theo fold là {max_pca}")
    if lda_dims is None:
        lda_dims = range(1, n_classes)
    lda_dims = sorted({int(d) for d in lda_dims if 1 <= int(d) < n_classes})
    if not lda_dims:
        raise ValueError("LDA cần ít nhất một số chiều trong [1, C-1]")

    fold_scores = {}
    for reducer_name, dimensions in (("PCA", pca_dims), ("LDA", lda_dims)):
        max_dim = max(dimensions)
        for fold_id, (train_idx, test_idx) in enumerate(folds):
            if reducer_name == "PCA":
                reducer = PCA(max_dim).fit(Xf[train_idx])
                Z_train = reducer.transform(Xf[train_idx])
                Z_test = reducer.transform(Xf[test_idx])
            else:
                pca_pre = PCA(lda_pca_dim).fit(Xf[train_idx])
                X_train_pre = pca_pre.transform(Xf[train_idx])
                X_test_pre = pca_pre.transform(Xf[test_idx])
                reducer = LDA(max_dim, pca_first=False).fit(X_train_pre, y[train_idx])
                Z_train = reducer.transform(X_train_pre)
                Z_test = reducer.transform(X_test_pre)
            for dim in dimensions:
                for classifier_name in ("k-NN", "Softmax"):
                    if classifier_name == "k-NN":
                        classifier = KNNClassifier(k=1, metric="euclidean")
                    else:
                        classifier = SoftmaxRegression(
                            lr=softmax_lr, n_iter=softmax_iterations, l2=1e-4,
                            random_state=random_state,
                        )
                    classifier.fit(Z_train[:, :dim], y[train_idx])
                    pred = classifier.predict(Z_test[:, :dim])
                    key = (reducer_name, classifier_name, dim)
                    fold_scores.setdefault(key, []).append(accuracy(y[test_idx], pred))

    records = []
    for (reducer, classifier, dim), scores in sorted(fold_scores.items()):
        records.append({
            "feature_space": reducer,
            "classifier": classifier,
            "n_components": dim,
            "accuracy_mean": float(np.mean(scores)),
            "accuracy_std": float(np.std(scores)),
            "fold_accuracy": [float(s) for s in scores],
        })

    # Cross-fitted embeddings: every sample is transformed by reducers that
    # were fit without that sample; in particular its label is absent from LDA.fit.
    max_export_pca = max(pca_dims)
    max_export_lda = max(lda_dims)
    Zpca_oof = np.empty((len(Xf), max_export_pca), dtype=np.float64)
    Zlda_oof = np.empty((len(Xf), max_export_lda), dtype=np.float64)
    test_seen = np.zeros(len(Xf), dtype=bool)
    for train_idx, test_idx in folds:
        pca_fold = PCA(max_export_pca).fit(Xf[train_idx])
        Zpca_oof[test_idx] = pca_fold.transform(Xf[test_idx])
        pca_pre = PCA(lda_pca_dim).fit(Xf[train_idx])
        X_train_pre = pca_pre.transform(Xf[train_idx])
        X_test_pre = pca_pre.transform(Xf[test_idx])
        lda_fold = LDA(max_export_lda, pca_first=False).fit(X_train_pre, y[train_idx])
        Zlda_oof[test_idx] = lda_fold.transform(X_test_pre)
        test_seen[test_idx] = True
    if not test_seen.all():
        raise RuntimeError("Các fold không tạo được embedding out-of-fold cho mọi mẫu")
    embeddings = {"labels": y.copy(), "pca_dims": np.asarray(pca_dims),
                  "lda_dims": np.asarray(lda_dims),
                  "lda_pre_pca_dim": np.asarray(lda_pca_dim),
                  "embedding_fit": np.asarray("out_of_fold")}
    embeddings.update({f"pca_{d}": Zpca_oof[:, :d] for d in pca_dims})
    embeddings.update({f"lda_{d}": Zlda_oof[:, :d] for d in lda_dims})
    return records, embeddings


def run_lda_pca_sweep(X, y, pca_dims=(60, 100, 150, 200, 280),
                      n_splits: int = 5, random_state: int = 0):
    """Đánh giá số chiều PCA tiền xử lý trước LDA bằng 1-NN Euclidean.

    Mỗi fold fit PCA và LDA riêng trên train; số chiều không khả dụng trong
    train fold bị loại khỏi kết quả thay vì âm thầm bị cắt.
    """
    Xf = flatten(np.asarray(X)) if np.asarray(X).ndim > 2 else np.asarray(X, dtype=float)
    y = np.asarray(y)
    folds = list(stratified_kfold(y, n_splits, random_state))
    max_train_samples = min(len(tr) for tr, _ in folds)
    max_dim = min(Xf.shape[1], max_train_samples - 1)
    rows = []
    for dim in sorted({int(d) for d in pca_dims if 1 <= int(d) <= max_dim}):
        scores = []
        for train_idx, test_idx in folds:
            pca = PCA(dim).fit(Xf[train_idx])
            X_train = pca.transform(Xf[train_idx])
            X_test = pca.transform(Xf[test_idx])
            lda = LDA(n_components=None, pca_first=False).fit(X_train, y[train_idx])
            Z_train = lda.transform(X_train)
            Z_test = lda.transform(X_test)
            classifier = KNNClassifier(k=1, metric="euclidean").fit(Z_train, y[train_idx])
            scores.append(accuracy(y[test_idx], classifier.predict(Z_test)))
        rows.append({"pca_before_lda": dim, "accuracy_mean": float(np.mean(scores)),
                     "accuracy_std": float(np.std(scores)),
                     "fold_accuracy": [float(value) for value in scores]})
    if not rows:
        raise ValueError(f"Không có chiều PCA trước LDA hợp lệ; giới hạn theo fold là {max_dim}")
    return rows


def make_clustering_test_embeddings(X, y, n_splits: int = 5,
                                    random_state: int = 0,
                                    lda_pca_dim: int = 100,
                                    lda_dims=(30, 39)):
    """Fit one train-fold PCA/LDA model and return only held-out embeddings.

    All returned feature vectors share the same fitted coordinate system, so
    they can be clustered together. Test labels are returned only for external
    purity evaluation; they are never passed to PCA or LDA fitting.
    """
    Xf = flatten(np.asarray(X)) if np.asarray(X).ndim > 2 else np.asarray(X, dtype=float)
    y = np.asarray(y)
    folds = list(stratified_kfold(y, n_splits, random_state))
    if not folds:
        raise ValueError("Khong co fold de tao clustering embedding")
    train_idx, test_idx = folds[0]
    n_classes = len(np.unique(y[train_idx]))
    max_rank = min(Xf.shape[1], len(train_idx) - n_classes)
    pca_dim = min(int(lda_pca_dim), max_rank)
    dimensions = sorted({int(dim) for dim in lda_dims
                         if 1 <= int(dim) < n_classes})
    if pca_dim < 1 or not dimensions:
        raise ValueError("Can PCA va it nhat mot chieu LDA kha dung")

    pca = PCA(pca_dim).fit(Xf[train_idx])
    Z_train = pca.transform(Xf[train_idx])
    Z_test = pca.transform(Xf[test_idx])
    lda = LDA(max(dimensions), pca_first=False).fit(Z_train, y[train_idx])
    Zlda_test = lda.transform(Z_test)

    embeddings = {
        "labels": y[test_idx].copy(),
        "sample_indices": test_idx.copy(),
        "fit_indices": train_idx.copy(),
        "pca_dims": np.asarray(sorted({d for d in (50, pca_dim) if d <= pca_dim})),
        "lda_dims": np.asarray(dimensions),
        "lda_pre_pca_dim": np.asarray(pca_dim),
        "embedding_fit": np.asarray("train_fit_test_projection"),
        "train_size": np.asarray(len(train_idx)),
        "test_size": np.asarray(len(test_idx)),
    }
    Zpca_test = pca.transform(Xf[test_idx])
    for dim in embeddings["pca_dims"]:
        embeddings[f"pca_{int(dim)}"] = Zpca_test[:, :int(dim)]
    for dim in dimensions:
        embeddings[f"lda_{dim}"] = Zlda_test[:, :dim]
    return embeddings


def run_pca_reconstruction_diagnostics(X, y, component_counts=(10, 50, 100, 200),
                                       variance_thresholds=(0.90, 0.95),
                                       n_splits: int = 5, random_state: int = 0):
    """Kiểm tra phương sai giữ lại và sai số tái tạo trong từng train fold.

    Mỗi fold dùng PCA fit riêng trên train. Sai số L2 bình phương trung bình
    theo ảnh được đối chiếu với tổng các trị riêng bị bỏ (có hiệu chỉnh
    ``(n_train - 1) / n_train`` vì ``explained_variance_`` dùng mẫu số n-1).
    Sai số MSE trên mỗi pixel bằng đại lượng này chia cho số pixel.
    """
    Xf = flatten(np.asarray(X)) if np.asarray(X).ndim > 2 else np.asarray(X, dtype=float)
    folds = list(stratified_kfold(np.asarray(y), n_splits, random_state))
    if not folds:
        raise ValueError("Không có fold để đánh giá")
    max_train = min(len(train_idx) for train_idx, _ in folds)
    max_components = min(Xf.shape[1], max_train - 1)
    component_counts = sorted({int(k) for k in component_counts
                               if 1 <= int(k) <= max_components})
    if not component_counts:
        raise ValueError(f"Không có k PCA hợp lệ; giới hạn theo fold là {max_components}")
    thresholds = tuple(float(q) for q in variance_thresholds)
    if any(not 0.0 < q < 1.0 for q in thresholds):
        raise ValueError("variance_thresholds phải nằm trong (0, 1)")

    rows = []
    for fold_id, (train_idx, _) in enumerate(folds):
        X_train = Xf[train_idx]
        pca = PCA(max_components).fit(X_train)
        cumulative = np.cumsum(pca.explained_variance_ratio_)
        n_train = len(X_train)
        for threshold in thresholds:
            k = min(int(np.searchsorted(cumulative, threshold, side="left") + 1),
                    max_components)
            rows.append({"fold": fold_id, "kind": "variance_threshold",
                         "threshold": threshold, "n_components": k,
                         "retained_variance": float(cumulative[k - 1])})

        for k in component_counts:
            scores = pca.transform(X_train)[:, :k]
            reconstruction = scores @ pca.components_[:k] + pca.mean_
            residual = X_train - reconstruction
            observed_sse_per_image = float(np.mean(np.sum(residual ** 2, axis=1)))
            discarded_sample_variance = float(np.sum(pca.explained_variance_[k:]))
            expected_sse_per_image = ((n_train - 1) / n_train) * discarded_sample_variance
            rows.append({"fold": fold_id, "kind": "reconstruction", "threshold": np.nan,
                         "n_components": k,
                         "retained_variance": float(cumulative[k - 1]),
                         "observed_sse_per_image": observed_sse_per_image,
                         "expected_sse_per_image": expected_sse_per_image,
                         "observed_mse_per_pixel": observed_sse_per_image / Xf.shape[1],
                         "expected_mse_per_pixel": expected_sse_per_image / Xf.shape[1],
                         "absolute_error": abs(observed_sse_per_image - expected_sse_per_image)})
    return rows


def run_pca_component_ablation(X, y, pca_dims=(10, 30, 50, 100),
                               dropped_components=(0, 3),
                               classifiers=("k-NN", "Softmax"),
                               n_splits: int = 5, random_state: int = 0,
                               softmax_iterations: int = 250,
                               softmax_lr: float = 0.2):
    """So sánh PCA thường với PCA bỏ PC đầu, fit riêng reducer trên train fold."""
    Xf = flatten(np.asarray(X)) if np.asarray(X).ndim > 2 else np.asarray(X, dtype=float)
    y = np.asarray(y)
    folds = list(stratified_kfold(y, n_splits, random_state))
    if not folds:
        raise ValueError("Không có fold để đánh giá")
    max_train = min(len(train_idx) for train_idx, _ in folds)
    max_components = min(Xf.shape[1], max_train - 1)
    pca_dims = sorted({int(d) for d in pca_dims if 1 <= int(d) <= max_components})
    dropped_components = sorted({int(d) for d in dropped_components if int(d) >= 0})
    if not pca_dims or not dropped_components:
        raise ValueError("Cần ít nhất một số chiều PCA và số PC bị bỏ hợp lệ")
    if max(pca_dims) + max(dropped_components) > max_components:
        raise ValueError(f"Tổng số PC cần vượt giới hạn train-fold {max_components}")
    invalid = set(classifiers) - {"k-NN", "Softmax"}
    if invalid:
        raise ValueError(f"Classifier không hỗ trợ: {sorted(invalid)}")

    scores = {}
    brightness_corr = {pc: [] for pc in range(max(dropped_components))}
    for train_idx, test_idx in folds:
        pca = PCA(max(pca_dims) + max(dropped_components)).fit(Xf[train_idx])
        Z_train = pca.transform(Xf[train_idx])
        Z_test = pca.transform(Xf[test_idx])
        intensity = Xf[train_idx].mean(axis=1)
        for pc in brightness_corr:
            pc_scores = Z_train[:, pc]
            corr = (float(np.corrcoef(pc_scores, intensity)[0, 1])
                    if np.std(pc_scores) > 0 and np.std(intensity) > 0 else 0.0)
            brightness_corr[pc].append(abs(corr))
        for dropped in dropped_components:
            for dim in pca_dims:
                start, stop = dropped, dropped + dim
                for classifier_name in classifiers:
                    if classifier_name == "k-NN":
                        classifier = KNNClassifier(k=1, metric="euclidean")
                    else:
                        classifier = SoftmaxRegression(
                            lr=softmax_lr, n_iter=softmax_iterations, l2=1e-4,
                            random_state=random_state,
                        )
                    classifier.fit(Z_train[:, start:stop], y[train_idx])
                    prediction = classifier.predict(Z_test[:, start:stop])
                    key = (dropped, dim, classifier_name)
                    scores.setdefault(key, []).append(accuracy(y[test_idx], prediction))

    rows = []
    for (dropped, dim, classifier_name), fold_scores in sorted(scores.items()):
        rows.append({"dropped_components": dropped, "n_components": dim,
                     "classifier": classifier_name,
                     "accuracy_mean": float(np.mean(fold_scores)),
                     "accuracy_std": float(np.std(fold_scores)),
                     "fold_accuracy": [float(value) for value in fold_scores]})
    correlations = {f"pc{pc + 1}_brightness_corr_mean": float(np.mean(values))
                    for pc, values in brightness_corr.items()}
    correlations.update({f"pc{pc + 1}_brightness_corr_std": float(np.std(values))
                         for pc, values in brightness_corr.items()})
    return rows, correlations


def run_knn_sweep(X, y, k_values=(1, 3, 5, 7, 9, 11), feature: str = "pca",
                  pca_dim: int = 50, n_splits: int = 5, random_state: int = 0):
    """Đánh giá các giá trị k trên cùng pipeline và các fold phân tầng."""
    rows = []
    for k in k_values:
        metric = "chi2" if feature == "lbp" else "euclidean"
        build = lambda k=k, metric=metric: make_pipeline(
            feature=feature, classifier=KNNClassifier(k=k, metric=metric),
            pca_dim=pca_dim,
        )
        result = cross_validate(build, X, y, n_splits=n_splits, random_state=random_state)
        rows.append({"k": int(k), "accuracy_mean": result["accuracy"],
                     "accuracy_std": result["accuracy_std"], "f1_macro": result["f1_macro"]})
    return rows


def run_softmax_lr_sweep(X, y, learning_rates=(0.01, 0.05, 0.1, 0.2),
                         pca_dim: int = 50, n_splits: int = 5,
                         random_state: int = 0, n_iter: int = 250,
                         l2: float = 1e-4):
    """5-fold sweep learning rate; trả bảng accuracy/loss và loss curve trung bình."""
    Xf = flatten(np.asarray(X)) if np.asarray(X).ndim > 2 else np.asarray(X, dtype=float)
    y = np.asarray(y)
    folds = list(stratified_kfold(y, n_splits, random_state))
    max_train = min(len(train_idx) for train_idx, _ in folds)
    pca_dim = min(int(pca_dim), Xf.shape[1], max_train - 1)
    if pca_dim < 1:
        raise ValueError("Không có chiều PCA hợp lệ trong train fold")
    rates = tuple(float(rate) for rate in learning_rates)
    if not rates or any(rate <= 0 or not np.isfinite(rate) for rate in rates):
        raise ValueError("learning_rates phải chứa các số hữu hạn dương")

    fold_accuracy = {rate: [] for rate in rates}
    loss_histories = {rate: [] for rate in rates}
    for train_idx, test_idx in folds:
        pca = PCA(pca_dim).fit(Xf[train_idx])
        Z_train = pca.transform(Xf[train_idx])
        Z_test = pca.transform(Xf[test_idx])
        for rate in rates:
            classifier = SoftmaxRegression(lr=rate, n_iter=n_iter, l2=l2,
                                           random_state=random_state)
            classifier.fit(Z_train, y[train_idx])
            fold_accuracy[rate].append(accuracy(y[test_idx], classifier.predict(Z_test)))
            loss_histories[rate].append(np.asarray(classifier.loss_history_, dtype=float))

    rows, mean_curves = [], {}
    for rate in rates:
        histories = np.stack(loss_histories[rate])
        scores = np.asarray(fold_accuracy[rate], dtype=float)
        curve = histories.mean(axis=0)
        mean_curves[rate] = curve
        rows.append({"learning_rate": rate,
                     "accuracy_mean": float(scores.mean()),
                     "accuracy_std": float(scores.std()),
                     "final_loss_mean": float(curve[-1]),
                     "final_loss_std": float(histories[:, -1].std()),
                     "fold_accuracy": [float(value) for value in scores]})
    return rows, mean_curves


def run_sklearn_comparison(X, y, random_state: int = 0, test_size: float = 0.2,
                           l2: float = 1e-4):
    """Rebuild the PCA/LDA subspace and classifier comparison table from scratch."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.decomposition import PCA as SklearnPCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier

    Xf = flatten(np.asarray(X)) if np.asarray(X).ndim > 2 else np.asarray(X, dtype=float)
    y = np.asarray(y)
    X_train, X_test, y_train, y_test = train_test_split_stratified(
        Xf, y, test_size=test_size, random_state=random_state
    )

    def principal_cosines(basis_a, basis_b):
        qa = np.linalg.qr(np.asarray(basis_a).T, mode="reduced")[0]
        qb = np.linalg.qr(np.asarray(basis_b).T, mode="reduced")[0]
        return np.linalg.svd(qa.T @ qb, compute_uv=False)

    rows = []
    custom_pca = PCA(10).fit(X_train)
    sklearn_pca = SklearnPCA(n_components=10, svd_solver="full").fit(X_train)
    pca_cosines = principal_cosines(custom_pca.components_, sklearn_pca.components_)
    rows.append({"comparison": "PCA subspace", "mean_cosine": float(pca_cosines.mean()),
                 "min_cosine": float(pca_cosines.min())})

    n_classes = len(np.unique(y_train))
    lda_pca_dim = min(X_train.shape[1], len(X_train) - n_classes)
    lda_pca = PCA(lda_pca_dim).fit(X_train)
    Z_train = lda_pca.transform(X_train)
    custom_lda = LDA(10, pca_first=False).fit(Z_train, y_train)
    sklearn_lda = LinearDiscriminantAnalysis(n_components=10, solver="eigen").fit(
        Z_train, y_train
    )
    lda_cosines = principal_cosines(custom_lda.components_, sklearn_lda.scalings_[:, :10].T)
    rows.append({"comparison": "LDA subspace", "mean_cosine": float(lda_cosines.mean()),
                 "min_cosine": float(lda_cosines.min())})

    Z_test_pca = custom_pca.transform(X_test)
    for k in (1, 3):
        custom_knn = KNNClassifier(k=k).fit(custom_pca.transform(X_train), y_train)
        sklearn_knn = KNeighborsClassifier(n_neighbors=k).fit(
            custom_pca.transform(X_train), y_train
        )
        pred_custom = custom_knn.predict(Z_test_pca)
        pred_sklearn = sklearn_knn.predict(Z_test_pca)
        row = {"comparison": f"k-NN k={k}",
               "accuracy_custom": accuracy(y_test, pred_custom),
               "accuracy_sklearn": accuracy(y_test, pred_sklearn),
               "prediction_agreement": float(np.mean(pred_custom == pred_sklearn)),
               "tie_count": 0, "mismatches_in_ties": 0, "mismatches_outside_ties": 0}
        if k > 1:
            _, neighbors, weights = custom_knn._neighbors(Z_test_pca)
            votes = (np.eye(len(custom_knn.classes_))[neighbors] * weights[:, :, None]).sum(axis=1)
            is_tie = np.sum(np.isclose(votes, votes.max(axis=1, keepdims=True),
                                       rtol=1e-12, atol=1e-15), axis=1) > 1
            mismatch = pred_custom != pred_sklearn
            row.update(tie_count=int(is_tie.sum()),
                       mismatches_in_ties=int(np.sum(mismatch & is_tie)),
                       mismatches_outside_ties=int(np.sum(mismatch & ~is_tie)))
        rows.append(row)

    softmax = SoftmaxRegression(lr=0.5, n_iter=1000, l2=l2,
                                random_state=random_state).fit(
                                    custom_pca.transform(X_train), y_train
                                )
    softmax_custom = softmax.predict(Z_test_pca)
    Z_train_softmax = custom_pca.transform(X_train)
    Z_test_softmax = Z_test_pca
    mean = Z_train_softmax.mean(axis=0)
    scale = Z_train_softmax.std(axis=0)
    scale[scale < 1e-12] = 1.0
    sklearn_logreg = LogisticRegression(
        C=1.0 / (len(X_train) * l2), max_iter=1000, solver="lbfgs"
    ).fit((Z_train_softmax - mean) / scale, y_train)
    logreg_pred = sklearn_logreg.predict((Z_test_softmax - mean) / scale)
    rows.append({"comparison": "Softmax / LogisticRegression",
                 "accuracy_custom": accuracy(y_test, softmax_custom),
                 "accuracy_sklearn": accuracy(y_test, logreg_pred),
                 "prediction_agreement": float(np.mean(softmax_custom == logreg_pred))})
    return rows


def most_confused_pairs(cm, labels, top_n: int = 10):
    """Trả về các cặp (nhãn thật, nhãn dự đoán, số lượng) sai nhiều nhất."""
    cm = np.asarray(cm)
    labels = np.asarray(labels)
    offdiag = cm.copy()
    np.fill_diagonal(offdiag, 0)
    flat = np.argsort(offdiag.ravel())[::-1]
    pairs = []
    for index in flat:
        count = int(offdiag.ravel()[index])
        if count <= 0 or len(pairs) >= top_n:
            break
        i, j = np.unravel_index(index, offdiag.shape)
        pairs.append((labels[i], labels[j], count))
    return pairs
