"""[TV1] Thí nghiệm cho phần LBP và tiền xử lý.

1. Khảo sát LBP: biến thể (basic / uniform / ri / riu2) × kích thước lưới -> accuracy, F1, thời gian (5-fold CV, 1-NN chi2)
2. Khảo sát bán kính LBP tròn (P, R)
3. Độ bền với che khuất: train trên ảnh sạch, test trên ảnh có kính / khẩu trang / khối ngẫu nhiên

Chạy (từ thư mục gốc repo):
    python experiments/tv1_lbp_experiments.py --data orl
    python experiments/tv1_lbp_experiments.py --data olivetti --align
    python experiments/tv1_lbp_experiments.py --data synthetic --quick --interim-knn     # chạy thử nhanh

Bộ phân lớp: KNNClassifier tự cài của TV2 (src/classifiers.py).
--interim-knn: dùng tạm KNeighborsClassifier của sklearn khi TV2 chưa xong – CHỈ để chạy thử,
               số liệu đưa vào báo cáo phải chạy lại không có cờ này.
Kết quả: CSV + hình trong outputs/tv1/.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import data, viz  # noqa: E402
from src.lbp import LBPExtractor, lbp_image  # noqa: E402
from src.metrics import classification_summary  # noqa: E402
from src.occlusion import KINDS, occlude_dataset  # noqa: E402
from src.pipelines import Flatten, Pipeline, make_pipeline  # noqa: E402
from src.preprocess import estimate_eye_position, preprocess_dataset  # noqa: E402


class _InterimKNN:
    """1-NN TẠM dựa trên sklearn (chỉ để chạy thử khi TV2 chưa xong, KHÔNG dùng cho báo cáo).

    chi2(a, b) = sum (a-b)^2 / (a+b) = -additive_chi2_kernel(a, b), tính vector hoá trong sklearn.
    """

    def __init__(self, metric: str):
        self.metric = metric

    def _dist(self, A, B):
        from sklearn.metrics.pairwise import additive_chi2_kernel, pairwise_distances
        if self.metric == "chi2":
            return -additive_chi2_kernel(A, B)
        return pairwise_distances(A, B, metric=self.metric)

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, np.float64), np.asarray(y)
        return self

    def predict(self, X):
        return self.y_[np.argmin(self._dist(np.asarray(X, np.float64), self.X_), axis=1)]


def make_knn(metric: str, interim: bool):
    if interim:
        return _InterimKNN(metric)
    from src.classifiers import KNNClassifier
    return KNNClassifier(k=1, metric=metric)


def evaluate(build, X_fit, X_eval, y, n_splits: int, seed: int) -> dict:
    """k-fold phân tầng: huấn luyện trên X_fit[train], đánh giá trên X_eval[test].

    X_eval khác X_fit khi muốn test trên ảnh bị che (train vẫn trên ảnh sạch).
    """
    rows, t_fit, t_pred = [], 0.0, 0.0
    for tr, te in data.stratified_kfold(y, n_splits, seed):
        pipe = build()
        t0 = time.perf_counter()
        pipe.fit(X_fit[tr], y[tr])
        t1 = time.perf_counter()
        y_hat = pipe.predict(X_eval[te])
        t_pred += time.perf_counter() - t1
        t_fit += t1 - t0
        rows.append(classification_summary(y[te], y_hat))
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        out[k], out[k + "_std"] = float(v.mean()), float(v.std())
    out["fit_time"], out["predict_time"] = t_fit / n_splits, t_pred / n_splits
    return out


def save_csv(rows: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  -> {path}")


# --------------------------------------------------------------------------- 1

def survey_variants_grids(X, y, methods, grids, args, out: Path):
    print("\n[1] Khảo sát biến thể LBP × kích thước lưới")
    rows = []
    for method in methods:
        for g in grids:
            build = lambda m=method, g=g: Pipeline([LBPExtractor(m, (g, g)), make_knn("chi2", args.interim_knn)])
            r = evaluate(build, X, X, y, args.splits, args.seed)
            n_feat = LBPExtractor(method, (g, g)).transform(X[:1]).shape[1]
            rows.append({"method": method, "grid": f"{g}x{g}", "n_features": n_feat,
                         "accuracy": round(r["accuracy"], 4), "accuracy_std": round(r["accuracy_std"], 4),
                         "f1_macro": round(r["f1_macro"], 4),
                         "fit_time_s": round(r["fit_time"], 3), "predict_time_s": round(r["predict_time"], 3)})
            print(f"  {method:8s} {g:2d}x{g:<2d} d={n_feat:6d}  acc={r['accuracy']:.3f}±{r['accuracy_std']:.3f}"
                  f"  F1={r['f1_macro']:.3f}  t_pred={r['predict_time']:.2f}s")
    save_csv(rows, out / "lbp_variant_grid.csv")
    curves = {m: [r["accuracy"] for r in rows if r["method"] == m] for m in methods}
    viz.plot_curves(grids, curves, "Kích thước lưới (g × g)", "Accuracy (5-fold CV)",
                    "LBP + 1-NN (chi2): ảnh hưởng của lưới ô và biến thể", save=out / "lbp_variant_grid.png")
    plt.close("all")
    best = max(rows, key=lambda r: r["accuracy"])
    return best["method"], int(best["grid"].split("x")[0])


# --------------------------------------------------------------------------- 2

def survey_radius(X, y, method, grid, configs, args, out: Path):
    print(f"\n[2] Khảo sát LBP tròn (P, R) – method={method}, lưới {grid}x{grid}")
    rows = []
    for P, R in configs:
        build = lambda P=P, R=R: Pipeline([LBPExtractor(method, (grid, grid), P, R),
                                           make_knn("chi2", args.interim_knn)])
        r = evaluate(build, X, X, y, args.splits, args.seed)
        rows.append({"P": P, "R": R, "accuracy": round(r["accuracy"], 4),
                     "accuracy_std": round(r["accuracy_std"], 4), "f1_macro": round(r["f1_macro"], 4),
                     "predict_time_s": round(r["predict_time"], 3)})
        print(f"  P={P:2d} R={R:<3}  acc={r['accuracy']:.3f}±{r['accuracy_std']:.3f}  F1={r['f1_macro']:.3f}")
    save_csv(rows, out / "lbp_radius.csv")


# --------------------------------------------------------------------------- 3

def occlusion_experiment(X, y, features, method, grid, args, out: Path):
    print("\n[3] Độ bền với che khuất (train: ảnh sạch, test: ảnh bị che)")
    eyes = estimate_eye_position(X)
    print(f"  vị trí mắt điển hình (tỉ lệ ảnh): {eyes}")
    idx = (0, len(X) // 2)
    viz.show_images([X[i] for i in idx] + [occlude_dataset(X[i:i + 1], k, args.seed, eyes)[0]
                                           for k in KINDS for i in idx],
                    ["sạch"] * 2 + [k for k in KINDS for _ in idx], ncols=4,
                    save=out / "occlusion_examples.png")
    plt.close("all")

    builders = {
        "lbp": lambda: Pipeline([LBPExtractor(method, (grid, grid)), make_knn("chi2", args.interim_knn)]),
        "pixel": lambda: Pipeline([Flatten(), make_knn("euclidean", args.interim_knn)]),
        "pca": lambda: make_pipeline("pca", make_knn("euclidean", args.interim_knn), pca_dim=50),
        "lda": lambda: make_pipeline("lda", make_knn("euclidean", args.interim_knn)),
    }
    conditions = ["clean"] + list(KINDS)
    X_views = {"clean": X, **{k: occlude_dataset(X, k, args.seed, eyes) for k in KINDS}}
    rows, acc = [], {}
    for feat in features:
        acc[feat] = []
        for cond in conditions:
            try:
                r = evaluate(builders[feat], X, X_views[cond], y, args.splits, args.seed)
            except NotImplementedError as e:
                print(f"  bỏ qua {feat}: {e}")
                acc.pop(feat)
                break
            acc[feat].append(r["accuracy"])
            rows.append({"feature": feat, "condition": cond, "accuracy": round(r["accuracy"], 4),
                         "f1_macro": round(r["f1_macro"], 4)})
            print(f"  {feat:6s} {cond:8s} acc={r['accuracy']:.3f}  F1={r['f1_macro']:.3f}")
    if not rows:
        return
    save_csv(rows, out / "occlusion.csv")

    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(acc)
    for i, (feat, vals) in enumerate(acc.items()):
        ax.bar(np.arange(len(conditions)) + i * width, vals, width, label=feat)
    ax.set_xticks(np.arange(len(conditions)) + width * (len(acc) - 1) / 2, conditions)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy khi test trên ảnh bị che khuất")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "occlusion.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="orl", choices=["orl", "olivetti", "synthetic"])
    ap.add_argument("--align", action="store_true", help="căn chỉnh mặt theo 2 mắt trước khi trích đặc trưng")
    ap.add_argument("--no-equalize", action="store_true")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="ít cấu hình hơn để chạy thử")
    ap.add_argument("--interim-knn", action="store_true", help="dùng tạm kNN của sklearn (chỉ để chạy thử)")
    ap.add_argument("--occ-features", default="lbp,pixel,pca,lda")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "tv1"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, names = data.load_dataset(args.data)
    print(f"Dữ liệu {args.data}: {X.shape}, {len(names)} người")
    Xp, info = preprocess_dataset(X, equalize=not args.no_equalize, align=args.align, return_info=True)
    if args.align:
        print(f"Căn chỉnh: {len(X) - info['n_align_fail']}/{len(X)} ảnh, giữ nguyên {info['n_align_fail']} ảnh; "
              f"vị trí mắt chuẩn {info.get('canonical')}")
    if args.interim_knn:
        print("CẢNH BÁO: đang dùng kNN của sklearn tạm thời – không dùng số liệu này cho báo cáo.")

    viz.show_images([X[i] for i in range(0, 40, 10)] + [Xp[i] for i in range(0, 40, 10)]
                    + [lbp_image(Xp[i], "uniform")[0] for i in range(0, 40, 10)],
                    ["gốc"] * 4 + ["tiền xử lý"] * 4 + ["LBP u2"] * 4, ncols=4,
                    save=out / "preprocess_lbp_examples.png")
    plt.close("all")

    methods = ["basic", "uniform", "ri", "riu2"]
    grids = [4, 7, 10] if args.quick else [3, 4, 5, 6, 7, 8, 10]
    try:
        method, grid = survey_variants_grids(Xp, y, methods, grids, args, out)
    except NotImplementedError as e:
        sys.exit(f"\nCần KNNClassifier của TV2 ({e}). Tạm thời chạy với --interim-knn.")
    print(f"  => tốt nhất: {method}, lưới {grid}x{grid}")

    radius_cfg = [(8, 1), (8, 2)] if args.quick else [(8, 1), (8, 2), (12, 2), (16, 2), (8, 3)]
    survey_radius(Xp, y, method, grid, radius_cfg, args, out)
    occlusion_experiment(Xp, y, args.occ_features.split(","), method, grid, args, out)
    print(f"\nXong. Kết quả trong {out}")


if __name__ == "__main__":
    main()
