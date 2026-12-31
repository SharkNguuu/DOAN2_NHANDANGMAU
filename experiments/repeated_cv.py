"""Kiểm định chéo lặp lại: 8 cấu hình của bảng nhận dạng chính × nhiều cách chia 5-fold khác nhau.

    python experiments/repeated_cv.py [--seeds 10] [--workers 5]

Bảng chính của báo cáo dùng một cách chia (seed 0), và siêu tham số cũng được chọn trên chính cách chia đó.
Script này giữ nguyên siêu tham số, đổi cách chia (seed 1, 2, ...; không dùng lại seed 0) để xem thứ hạng các
cấu hình có ổn định không. ± là độ lệch chuẩn của accuracy giữa các cách chia.
Kết quả: outputs/repeated_cv.csv và report/tables/repeated_cv.md.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):      # mỗi tiến trình con ít luồng, tránh tranh CPU
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from src import data  # noqa: E402
from src.classifiers import KNNClassifier, SoftmaxRegression  # noqa: E402
from src.pipelines import cross_validate, make_pipeline  # noqa: E402
from src.preprocess import preprocess_dataset  # noqa: E402

FEATURES = {"LBP": dict(feature="lbp"), "PCA": dict(feature="pca", pca_dim=50),
            "LDA": dict(feature="lda", pca_dim=100), "LBP + PCA": dict(feature="lbp+pca", pca_dim=100)}


def make_classifier(name: str, feature: str):
    if name == "k-NN":
        return KNNClassifier(1, "chi2" if feature == "lbp" else "euclidean")
    return SoftmaxRegression(lr=0.2, n_iter=250, l2=1e-4, random_state=0)


def run_seed(seed: int) -> list[dict]:
    X, y, _ = data.load_dataset("olivetti")
    X = preprocess_dataset(X, equalize=True, align=False)
    rows = []
    for fname, cfg in FEATURES.items():
        for cname in ("k-NN", "Softmax"):
            r = cross_validate(lambda: make_pipeline(classifier=make_classifier(cname, cfg["feature"]), **cfg),
                               X, y, n_splits=5, random_state=seed)
            rows.append({"seed": seed, "feature": fname, "classifier": cname, "accuracy": r["accuracy"],
                         "f1_macro": r["f1_macro"], "errors": int(round((1 - r["accuracy"]) * len(y)))})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    data.load_dataset("olivetti")           # tải dữ liệu một lần trước khi chia tiến trình
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(run_seed, range(1, args.seeds + 1)) for r in part]

    out = ROOT / "outputs" / "repeated_cv.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = ["| Đặc trưng | Bộ phân lớp | Accuracy | F1 macro | Số ảnh sai/400 (ít nhất – nhiều nhất) |",
             "| --- | --- | --- | --- | --- |"]
    for fname in FEATURES:
        for cname in ("k-NN", "Softmax"):
            sel = [r for r in rows if (r["feature"], r["classifier"]) == (fname, cname)]
            acc = np.array([r["accuracy"] for r in sel])
            err = [r["errors"] for r in sel]
            lines.append(f"| {fname} | {cname} | {acc.mean():.2%} ± {acc.std() * 100:.2f} | "
                         f"{np.mean([r['f1_macro'] for r in sel]):.3f} | {min(err)} – {max(err)} |")
    (ROOT / "report" / "tables" / "repeated_cv.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{args.seeds} cách chia 5-fold (seed 1–{args.seeds})")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
