"""PCA reconstruction/variance checks and first-component ablation for TV2."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.tv2_experiments import (  # noqa: E402
    run_pca_component_ablation,
    run_pca_reconstruction_diagnostics,
    run_identity_cv,
)
from src.data import flatten, load_dataset, stratified_kfold  # noqa: E402
from src.pca_lda import PCA  # noqa: E402
from src.preprocess import preprocess_dataset  # noqa: E402


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y, names = load_dataset("olivetti")
    X = preprocess_dataset(X, equalize=True, align=False)
    Xf = flatten(X)

    cv_results = run_identity_cv(X, y, n_splits=5, random_state=0)
    cv_rows = [{"feature_space": feature, "classifier": classifier,
                **{key: value for key, value in result.items()
                   if key != "confusion_matrix"}}
               for (feature, classifier), result in cv_results.items()]
    _write_csv(out_dir / "tv2_cv_validation.csv", cv_rows)

    reconstruction_rows = run_pca_reconstruction_diagnostics(Xf, y)
    _write_csv(out_dir / "pca_reconstruction_diagnostics.csv", reconstruction_rows)
    reconstruction = [row for row in reconstruction_rows if row["kind"] == "reconstruction"]
    max_identity_error = max(row["absolute_error"] for row in reconstruction)

    ablation_rows, brightness = run_pca_component_ablation(Xf, y)
    _write_csv(out_dir / "pca_component_ablation.csv", [
        {**row, "fold_accuracy": ";".join(f"{value:.6f}" for value in row["fold_accuracy"])}
        for row in ablation_rows
    ])
    _write_csv(out_dir / "pca_brightness_correlation.csv", [brightness])

    train_idx, test_idx = next(stratified_kfold(y, n_splits=5, random_state=0))
    pca = PCA(100).fit(Xf[train_idx])
    Z_test = pca.transform(Xf[test_idx])
    sample_ids = test_idx[:4]
    component_counts = (10, 50, 100)
    fig, axes = plt.subplots(len(sample_ids), len(component_counts) + 1,
                             figsize=(10, 9), squeeze=False)
    for row_idx, sample_id in enumerate(sample_ids):
        axes[row_idx, 0].imshow(X[sample_id], cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 0].set_title(f"Gốc: {names[y[sample_id]]}")
        for col_idx, k in enumerate(component_counts, start=1):
            reconstructed = (Z_test[row_idx, :k] @ pca.components_[:k] + pca.mean_)
            axes[row_idx, col_idx].imshow(
                reconstructed.reshape(X.shape[1:]), cmap="gray", vmin=0, vmax=1
            )
            axes[row_idx, col_idx].set_title(f"Tái tạo k={k}")
        for ax in axes[row_idx]:
            ax.axis("off")
    fig.suptitle("PCA reconstruction — fold 0, mean/components fit on train only")
    fig.tight_layout()
    fig.savefig(out_dir / "pca_reconstruction_k.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"Olivetti: {len(X)} images, shape={X.shape[1:]}, 5-fold stratified seed=0")
    print("Current supervised CV results:")
    for row in cv_rows:
        print(f"{row['feature_space']:<8} {row['classifier']:<8}: "
              f"{row['accuracy']:.4f} ± {row['accuracy_std']:.4f}, "
              f"F1={row['f1_macro']:.4f}")
    print(f"max |observed - eigenvalue-tail| reconstruction SSE/image: {max_identity_error:.3e}")
    print("PCA component ablation (5-fold accuracy):")
    for row in ablation_rows:
        print(f"drop={row['dropped_components']:>1}, k={row['n_components']:>3}, "
              f"{row['classifier']:<7}: {row['accuracy_mean']:.4f} ± {row['accuracy_std']:.4f}")
    print("Absolute correlation of PC1–PC3 scores with per-image mean intensity:")
    for pc in range(1, 4):
        print(f"PC{pc}: {brightness[f'pc{pc}_brightness_corr_mean']:.4f} "
              f"± {brightness[f'pc{pc}_brightness_corr_std']:.4f}")
    print(f"Wrote diagnostics and reconstruction figure to {out_dir}")


if __name__ == "__main__":
    main()
