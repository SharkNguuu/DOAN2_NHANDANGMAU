"""Regenerate every PCA/LDA figure and result table embedded in the report."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from experiments.pca_lda_experiments import (  # noqa: E402
    run_dimension_sweep,
    run_identity_cv,
    run_knn_sweep,
    run_lda_pca_sweep,
    run_pca_component_ablation,
    run_pca_reconstruction_diagnostics,
    run_sklearn_comparison,
    run_softmax_lr_sweep,
    make_clustering_test_embeddings,
)
from src import data, viz  # noqa: E402
from src.pca_lda import LDA, PCA, components_as_images  # noqa: E402
from src.preprocess import preprocess_dataset  # noqa: E402

FIG_DIR = ROOT / "report" / "figures" / "pca_lda"
TABLE_DIR = ROOT / "report" / "tables" / "pca_lda"
OUTPUT_DIR = ROOT / "outputs"


def _serializable(value):
    if isinstance(value, np.ndarray):
        return json.dumps(value.tolist(), ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _serializable(value) for key, value in row.items()})


def _write_markdown(path: Path, rows: list[dict], columns: list[str], headers=None) -> None:
    if not rows:
        return
    labels = headers or columns
    lines = ["| " + " | ".join(labels) + " |",
             "| " + " | ".join("---" for _ in labels) + " |"]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, (float, np.floating)):
                value = f"{value:.4f}"
            values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fold_figure_data(X, y, names):
    Xf = data.flatten(X)
    train_idx, test_idx = next(data.stratified_kfold(y, n_splits=5, random_state=0))
    max_components = min(Xf.shape[1], len(train_idx) - 1)
    pca = PCA(max_components).fit(Xf[train_idx])

    viz.show_images([pca.mean_.reshape(X.shape[1:])], ["Train-fold mean"],
                    ncols=1, figsize_per=3.2, save=FIG_DIR / "mean_face.png")
    viz.show_images(components_as_images(pca.components_[:16], X.shape[1:]),
                    [f"PC{i + 1}" for i in range(16)], ncols=4, figsize_per=2.1,
                    suptitle="Eigenfaces — PCA fitted on fold 0 train",
                    save=FIG_DIR / "eigenfaces.png")

    lda_pca = PCA(100).fit(Xf[train_idx])
    Z_train = lda_pca.transform(Xf[train_idx])
    lda = LDA(16, pca_first=False).fit(Z_train, y[train_idx])
    fisher_components = lda.components_ @ lda_pca.components_
    viz.show_images(components_as_images(fisher_components, X.shape[1:]),
                    [f"FF{i + 1}" for i in range(16)], ncols=4, figsize_per=2.1,
                    suptitle="Fisherfaces — PCA 100 then LDA, fold 0 train",
                    save=FIG_DIR / "fisherfaces.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    dimensions = np.arange(1, len(cumulative) + 1)
    ax.plot(dimensions, cumulative, color="#2457a7")
    ax.axhline(0.90, color="#d97706", linestyle="--", label="90%")
    ax.axhline(0.95, color="#b91c1c", linestyle="--", label="95%")
    ax.set(xlabel="Số thành phần PCA", ylabel="Phương sai tích lũy",
           title="PCA variance — fold 0 train")
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_cumulative_variance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    Z_test = pca.transform(Xf[test_idx])
    sample_ids = test_idx[:4]
    component_counts = (10, 50, 100)
    fig, axes = plt.subplots(len(sample_ids), len(component_counts) + 1,
                             figsize=(10, 9), squeeze=False)
    for row_idx, sample_id in enumerate(sample_ids):
        axes[row_idx, 0].imshow(X[sample_id], cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 0].set_title(f"Gốc: {names[y[sample_id]]}")
        for col_idx, k in enumerate(component_counts, start=1):
            reconstructed = Z_test[row_idx, :k] @ pca.components_[:k] + pca.mean_
            axes[row_idx, col_idx].imshow(
                reconstructed.reshape(X.shape[1:]), cmap="gray", vmin=0, vmax=1
            )
            axes[row_idx, col_idx].set_title(f"Tái tạo k={k}")
        for ax in axes[row_idx]:
            ax.axis("off")
    fig.suptitle("PCA reconstruction — test fold; mean/components fit on train only")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pca_reconstruction.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return pca, train_idx


def _plot_dimension_sweep(rows, feature_space: str, filename: str) -> None:
    subset = [row for row in rows if row["feature_space"] == feature_space]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for classifier in ("k-NN", "Softmax"):
        curve = sorted((row for row in subset if row["classifier"] == classifier),
                       key=lambda row: row["n_components"])
        ax.errorbar([row["n_components"] for row in curve],
                    [row["accuracy_mean"] for row in curve],
                    yerr=[row["accuracy_std"] for row in curve],
                    marker="o", capsize=3, label=classifier)
    ax.set(xlabel="Số thành phần", ylabel="Accuracy",
           title=f"{feature_space} dimension sweep (5-fold)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_sweeps(cv_rows, cv_results, dimension_rows, lda_rows, knn_rows,
                 lr_rows, lr_curves, labels):
    for feature_space, filename in (("PCA", "pca_dimension_sweep.png"),
                                    ("LDA", "lda_dimension_sweep.png")):
        _plot_dimension_sweep(dimension_rows, feature_space, filename)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar([row["pca_before_lda"] for row in lda_rows],
                [row["accuracy_mean"] for row in lda_rows],
                yerr=[row["accuracy_std"] for row in lda_rows],
                marker="o", capsize=3, color="#2457a7")
    ax.set(xlabel="Chiều PCA trước LDA", ylabel="Accuracy 1-NN",
           title="PCA before LDA (5-fold)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lda_pre_pca_sweep.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar([row["k"] for row in knn_rows],
                [row["accuracy_mean"] for row in knn_rows],
                yerr=[row["accuracy_std"] for row in knn_rows],
                marker="o", capsize=3, color="#2457a7")
    ax.set(xlabel="k", ylabel="Accuracy", title="k-NN sweep — PCA 50 (5-fold)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "knn_k_sweep.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rates = [row["learning_rate"] for row in lr_rows]
    axes[0].errorbar(rates, [row["accuracy_mean"] for row in lr_rows],
                     yerr=[row["accuracy_std"] for row in lr_rows],
                     marker="o", capsize=3, color="#2457a7")
    axes[0].set(xlabel="Learning rate", ylabel="Accuracy", title="CV accuracy")
    axes[0].set_xscale("log")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(alpha=0.25)
    for rate, curve in lr_curves.items():
        axes[1].plot(np.arange(1, len(curve) + 1), curve, label=f"lr={rate:g}")
    axes[1].set(xlabel="Epoch", ylabel="Cross-entropy + L2", title="Mean train loss")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "softmax_learning_rates.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    best_key = max(cv_results, key=lambda key: cv_results[key]["accuracy"])
    best = cv_results[best_key]
    viz.plot_confusion_matrix(best["confusion_matrix"], labels=labels,
                              title=f"Best CV: {best_key[0]} + {best_key[1]}",
                              save=FIG_DIR / "confusion_matrix.png")
    cm_rows = []
    for index, label in enumerate(labels):
        cm_rows.append({"true_label": label,
                        **{str(pred_label): int(best["confusion_matrix"][index, j])
                           for j, pred_label in enumerate(labels)}})
    _write_csv(TABLE_DIR / "confusion_matrix.csv", cm_rows)
    return best_key


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y, names = data.load_dataset("olivetti")
    X = preprocess_dataset(X, equalize=True, align=False)

    print("Running 5-fold identity CV ...")
    cv_results = run_identity_cv(X, y, n_splits=5, random_state=0)
    cv_rows = [{"feature_space": feature, "classifier": classifier,
                **{key: value for key, value in result.items()
                   if key != "confusion_matrix"}}
               for (feature, classifier), result in cv_results.items()]
    _write_csv(TABLE_DIR / "cv_results.csv", cv_rows)
    _write_markdown(TABLE_DIR / "cv_results.md", cv_rows,
                    ["feature_space", "classifier", "accuracy", "accuracy_std",
                     "f1_macro", "fit_time", "predict_time"],
                    ["Đặc trưng", "Bộ phân lớp", "Accuracy", "Std", "F1 macro",
                     "Train (s/fold)", "Predict (s/fold)"])

    print("Running dimension and hyperparameter sweeps ...")
    dimension_rows, _ = run_dimension_sweep(
        X, y, n_splits=5, random_state=0, softmax_iterations=250,
        softmax_lr=0.2, lda_pca_dim=100,
    )
    lda_rows = run_lda_pca_sweep(X, y, n_splits=5, random_state=0)
    knn_rows = run_knn_sweep(X, y, pca_dim=50, n_splits=5, random_state=0)
    lr_rows, lr_curves = run_softmax_lr_sweep(X, y, pca_dim=50,
                                               n_splits=5, random_state=0)
    _write_csv(TABLE_DIR / "dimension_sweep.csv", dimension_rows)
    _write_csv(TABLE_DIR / "lda_pre_pca_sweep.csv", lda_rows)
    _write_csv(TABLE_DIR / "knn_k_sweep.csv", knn_rows)
    _write_csv(TABLE_DIR / "softmax_learning_rates.csv", lr_rows)

    pca_dims = sorted({row["n_components"] for row in dimension_rows
                       if row["feature_space"] == "PCA"})
    lda_dims = sorted({row["n_components"] for row in dimension_rows
                       if row["feature_space"] == "LDA"})
    for space, dimensions, filename in (
            ("PCA", pca_dims, "pca_dimension_sweep.md"),
            ("LDA", lda_dims, "lda_dimension_sweep.md")):
        summary_rows = []
        for classifier in ("k-NN", "Softmax"):
            by_dim = {(row["n_components"]): row for row in dimension_rows
                      if row["feature_space"] == space and
                      row["classifier"] == classifier}
            summary_rows.append({
                "classifier": classifier,
                **{str(dim): (f"{by_dim[dim]['accuracy_mean']:.4f} ± "
                              f"{by_dim[dim]['accuracy_std']:.4f}")
                   for dim in dimensions},
            })
        _write_markdown(TABLE_DIR / filename, summary_rows,
                        ["classifier", *[str(dim) for dim in dimensions]],
                        ["Classifier", *[str(dim) for dim in dimensions]])

    lda_pre_summary = [{
        "pca_before_lda": row["pca_before_lda"],
        "accuracy_mean": f"{row['accuracy_mean']:.4f}",
        "accuracy_std": f"{row['accuracy_std']:.4f}",
    } for row in lda_rows]
    _write_markdown(TABLE_DIR / "lda_pre_pca_sweep.md", lda_pre_summary,
                    ["pca_before_lda", "accuracy_mean", "accuracy_std"],
                    ["PCA before LDA", "1-NN accuracy mean", "Std"])

    knn_summary = [{"k": row["k"],
                    "accuracy_mean": f"{row['accuracy_mean']:.4f}",
                    "accuracy_std": f"{row['accuracy_std']:.4f}"}
                   for row in knn_rows]
    _write_markdown(TABLE_DIR / "knn_k_sweep.md", knn_summary,
                    ["k", "accuracy_mean", "accuracy_std"],
                    ["k", "Accuracy mean", "Std"])
    lr_summary = [{"learning_rate": row["learning_rate"],
                   "accuracy_mean": f"{row['accuracy_mean']:.4f}",
                   "accuracy_std": f"{row['accuracy_std']:.4f}",
                   "final_loss_mean": f"{row['final_loss_mean']:.4f}"}
                  for row in lr_rows]
    _write_markdown(TABLE_DIR / "softmax_learning_rates.md", lr_summary,
                    ["learning_rate", "accuracy_mean", "accuracy_std", "final_loss_mean"],
                    ["Learning rate", "Accuracy mean", "Std", "Final train loss"])

    clustering_embeddings = make_clustering_test_embeddings(
        X, y, n_splits=5, random_state=0, lda_pca_dim=100,
    )
    np.savez_compressed(OUTPUT_DIR / "clustering_embeddings_test.npz",
                        **clustering_embeddings)

    print("Running PCA reconstruction and ablation checks ...")
    reconstruction_rows = run_pca_reconstruction_diagnostics(X, y)
    ablation_rows, brightness = run_pca_component_ablation(X, y)
    _write_csv(TABLE_DIR / "pca_reconstruction_diagnostics.csv", reconstruction_rows)
    _write_csv(TABLE_DIR / "pca_component_ablation.csv", ablation_rows)
    _write_csv(TABLE_DIR / "pca_brightness_correlation.csv", [brightness])
    ablation_summary = []
    for dim in sorted({row["n_components"] for row in ablation_rows}):
        row_by_key = {(row["dropped_components"], row["classifier"]): row
                      for row in ablation_rows if row["n_components"] == dim}
        ablation_summary.append({
            "n_components": dim,
            "knn_pc1": (f"{row_by_key[(0, 'k-NN')]['accuracy_mean']:.4f} ± "
                        f"{row_by_key[(0, 'k-NN')]['accuracy_std']:.4f}"),
            "knn_pc4": (f"{row_by_key[(3, 'k-NN')]['accuracy_mean']:.4f} ± "
                        f"{row_by_key[(3, 'k-NN')]['accuracy_std']:.4f}"),
            "softmax_pc1": (f"{row_by_key[(0, 'Softmax')]['accuracy_mean']:.4f} ± "
                            f"{row_by_key[(0, 'Softmax')]['accuracy_std']:.4f}"),
            "softmax_pc4": (f"{row_by_key[(3, 'Softmax')]['accuracy_mean']:.4f} ± "
                            f"{row_by_key[(3, 'Softmax')]['accuracy_std']:.4f}"),
        })
    _write_markdown(TABLE_DIR / "pca_component_ablation.md", ablation_summary,
                    ["n_components", "knn_pc1", "knn_pc4", "softmax_pc1", "softmax_pc4"],
                    ["k", "PC1…PCk k-NN", "PC4…PC(k+3) k-NN",
                     "PC1…PCk Softmax", "PC4…PC(k+3) Softmax"])

    print("Comparing with scikit-learn ...")
    sklearn_rows = run_sklearn_comparison(X, y, random_state=0)
    _write_csv(TABLE_DIR / "sklearn_comparison.csv", sklearn_rows)
    _write_markdown(TABLE_DIR / "sklearn_comparison.md", sklearn_rows,
                    ["comparison", "mean_cosine", "min_cosine", "accuracy_custom",
                     "accuracy_sklearn", "prediction_agreement", "tie_count",
                     "mismatches_in_ties", "mismatches_outside_ties"],
                    ["Đối chiếu", "Mean cosine", "Min cosine", "Accuracy mình",
                     "Accuracy sklearn", "Agreement", "Ties", "Sai trong ties",
                     "Sai ngoài ties"])

    _fold_figure_data(X, y, names)
    best_key = _plot_sweeps(cv_rows, cv_results, dimension_rows, lda_rows,
                            knn_rows, lr_rows, lr_curves, names)
    max_identity_error = max(row["absolute_error"] for row in reconstruction_rows
                             if row["kind"] == "reconstruction")
    print(f"Best CV: {best_key}; max reconstruction identity error={max_identity_error:.3e}")
    print(f"Figures: {FIG_DIR.relative_to(ROOT)}")
    print(f"Tables: {TABLE_DIR.relative_to(ROOT)}")
    print(f"Held-out clustering embeddings: {(OUTPUT_DIR / 'clustering_embeddings_test.npz').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
