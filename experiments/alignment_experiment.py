"""Thí nghiệm: căn chỉnh theo 2 mắt có giúp khi ảnh bị lệch vị trí/góc không?

Olivetti đã được căn giữa sẵn nên căn chỉnh không còn gì để sửa (mục 6.2.3 báo cáo).
Ở đây ta làm lệch ảnh một cách có kiểm soát (xoay, co giãn, dịch ngẫu nhiên, seed cố định)
để mô phỏng ảnh chụp tự do, rồi so sánh 1-NN trên LBP và pixel thô:
    gốc | lệch, không căn chỉnh | lệch, có căn chỉnh

Chạy:  python experiments/alignment_experiment.py [--interim-knn] [--max-angle 12] [--max-shift 0.06]
Kết quả: outputs/lbp/alignment_perturbed.csv, alignment_perturbed.png, alignment_perturbed_examples.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
if hasattr(sys.stdout, "reconfigure"):  # Jupyter không có hàm này
    sys.stdout.reconfigure(encoding="utf-8")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lbp_experiments import evaluate, make_knn, save_csv  # noqa: E402
from src import data, viz  # noqa: E402
from src.lbp import LBPExtractor  # noqa: E402
from src.pipelines import Flatten, Pipeline  # noqa: E402
from src.preprocess import preprocess_dataset  # noqa: E402


def perturb(X: np.ndarray, max_angle: float, max_scale: float, max_shift: float, seed: int):
    """Mỗi ảnh: xoay đều trong ±max_angle độ, co giãn trong 1±max_scale, dịch trong ±max_shift kích thước.

    Viền ngoài được điền bằng giá trị mép (BORDER_REPLICATE) để không tạo cạnh giả.
    """
    rng = np.random.default_rng(seed)
    out, params = [], []
    for im in X:
        H, W = im.shape
        a = rng.uniform(-max_angle, max_angle)
        s = 1 + rng.uniform(-max_scale, max_scale)
        dx, dy = rng.uniform(-max_shift, max_shift, 2) * (W, H)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), a, s)
        M[:, 2] += (dx, dy)
        out.append(cv2.warpAffine(im.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE))
        params.append((a, s, dx, dy))
    return np.stack(out), np.array(params)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="olivetti")
    ap.add_argument("--max-angle", type=float, default=12.0)
    ap.add_argument("--max-scale", type=float, default=0.10)
    ap.add_argument("--max-shift", type=float, default=0.06)
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--interim-knn", action="store_true", help="dùng 1-NN tạm của sklearn khi chưa có KNNClassifier")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "lbp"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y, _ = data.load_dataset(args.data)
    Xpert, params = perturb(X, args.max_angle, args.max_scale, args.max_shift, args.seed)
    print(f"Làm lệch {len(X)} ảnh: xoay ±{args.max_angle}°, co giãn ±{args.max_scale:.0%}, dịch ±{args.max_shift:.0%}")

    sets = {"gốc": preprocess_dataset(X, equalize=True, align=False),
            "lệch": preprocess_dataset(Xpert, equalize=True, align=False)}
    Xal, info = preprocess_dataset(Xpert, equalize=True, align=True, return_info=True)
    sets["lệch + căn chỉnh"] = Xal
    print(f"  căn chỉnh: dò được mắt {info['n_detected']}/{len(X)}, giữ nguyên {info['n_align_fail']} ảnh")

    feats = {
        "LBP uniform 5×5, 1-NN chi2": lambda: Pipeline([LBPExtractor("uniform", (5, 5)), make_knn("chi2", args.interim_knn)]),
        "Pixel thô, 1-NN Euclid": lambda: Pipeline([Flatten(), make_knn("euclidean", args.interim_knn)]),
    }
    rows = []
    for fname, build in feats.items():
        for sname, Xs in sets.items():
            r = evaluate(build, Xs, Xs, y, args.splits, args.seed)
            rows.append({"feature": fname, "condition": sname, "accuracy": round(r["accuracy"], 4),
                         "accuracy_std": round(r["accuracy_std"], 4), "f1_macro": round(r["f1_macro"], 4)})
            print(f"  {fname:28s} {sname:16s} acc={r['accuracy']:.3f} ± {r['accuracy_std']:.3f}")
    save_csv(rows, out / "alignment_perturbed.csv")

    # Biểu đồ cột
    conds = list(sets)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.38
    for i, fname in enumerate(feats):
        acc = [next(r["accuracy"] for r in rows if r["feature"] == fname and r["condition"] == c) for c in conds]
        bars = ax.bar(np.arange(len(conds)) + (i - 0.5) * w, acc, w, label=fname)
        ax.bar_label(bars, [f"{a:.1%}" for a in acc], fontsize=8, padding=2)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel("Accuracy (5-fold CV)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Căn chỉnh theo 2 mắt trên ảnh bị lệch")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "alignment_perturbed.png", dpi=150)
    plt.close(fig)

    # Ảnh minh hoạ: 6 ảnh gốc / lệch / sau căn chỉnh
    idx = np.argsort(-np.abs(params[:, 0]))[:6]
    imgs = [sets["gốc"][i] for i in idx] + [sets["lệch"][i] for i in idx] + [Xal[i] for i in idx]
    titles = ["gốc"] * 6 + [f"lệch {params[i, 0]:+.0f}°" for i in idx] + [
        "căn chỉnh" if info["align_ok"][i] else "giữ nguyên" for i in idx]
    viz.show_images(imgs, titles, ncols=6, save=out / "alignment_perturbed_examples.png")
    plt.close("all")
    print(f"Xong. Kết quả trong {out}")


if __name__ == "__main__":
    main()
