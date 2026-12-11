"""Sinh hình minh hoạ cho báo cáo (report/figures/lbp/) từ tập Olivetti (và LFW nếu đã tải).

Chạy:  python experiments/lbp_make_figures.py
Hình kết quả (biểu đồ khảo sát, che khuất) được chép từ outputs/ nếu đã chạy lbp_experiments.py.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import data, viz  # noqa: E402
from src.lbp import grid_histogram, lbp_image  # noqa: E402
from src.occlusion import KINDS, occlude_dataset  # noqa: E402
from src.preprocess import align_dataset, detect_eyes, estimate_eye_position, preprocess_dataset  # noqa: E402

OUT = ROOT / "report" / "figures" / "lbp"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, names = data.load_olivetti()
    Xp = preprocess_dataset(X)

    # 1. Ảnh mẫu: 1 ảnh/người của 16 người đầu + 10 ảnh của 1 người
    viz.show_images([X[y == c][0] for c in range(16)], names[:16], ncols=8,
                    save=OUT / "samples.png")
    viz.show_images(X[y == 3], [f"{names[3]} #{k + 1}" for k in range(10)], ncols=10,
                    save=OUT / "one_person.png")

    # 2. Ảnh trung bình, độ lệch chuẩn, phân bố độ sáng
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    ax[0].imshow(X.mean(0), cmap="gray"); ax[0].set_title("Ảnh trung bình"); ax[0].axis("off")
    ax[1].imshow(X.std(0), cmap="magma"); ax[1].set_title("Độ lệch chuẩn theo điểm ảnh"); ax[1].axis("off")
    ax[2].hist(X.mean(axis=(1, 2)), bins=30, color="0.5"); ax[2].set_title("Độ sáng trung bình mỗi ảnh")
    fig.tight_layout(); fig.savefig(OUT / "eda.png", dpi=150); plt.close(fig)

    # 3. Cân bằng histogram: ảnh + histogram trước / sau
    i = int(np.argmin(X.mean(axis=(1, 2))))          # ảnh tối nhất -> thấy rõ tác dụng
    fig, ax = plt.subplots(1, 4, figsize=(13, 3))
    ax[0].imshow(X[i], cmap="gray", vmin=0, vmax=1); ax[0].set_title("Gốc"); ax[0].axis("off")
    ax[1].hist(X[i].ravel(), bins=64, color="0.5"); ax[1].set_title("Histogram gốc")
    ax[2].imshow(Xp[i], cmap="gray", vmin=0, vmax=1); ax[2].set_title("Sau cân bằng"); ax[2].axis("off")
    ax[3].hist(Xp[i].ravel(), bins=64, color="0.5"); ax[3].set_title("Histogram sau cân bằng")
    fig.tight_layout(); fig.savefig(OUT / "equalize_hist.png", dpi=150); plt.close(fig)

    # 4. Điểm mắt dò được + ảnh trước / sau căn chỉnh
    idx = [0, 50, 100, 150, 200, 250, 300, 350]
    fig, ax = plt.subplots(1, len(idx), figsize=(16, 2.4))
    for a, k in zip(ax, idx):
        e = detect_eyes(X[k])
        a.imshow(X[k], cmap="gray"); a.axis("off")
        if e:
            a.plot([e[0][0], e[1][0]], [e[0][1], e[1][1]], "r+-", ms=10)
    fig.tight_layout(); fig.savefig(OUT / "eye_detection.png", dpi=150); plt.close(fig)
    Xa, info = align_dataset(X)
    viz.show_images([X[k] for k in idx] + [Xa[k] for k in idx],
                    ["gốc"] * len(idx) + ["căn chỉnh" if info["align_ok"][k] else "giữ nguyên" for k in idx],
                    ncols=len(idx), save=OUT / "alignment.png")

    # 5. Ảnh mã LBP các biến thể
    maps = [lbp_image(Xp[0], m)[0] for m in ("basic", "uniform", "ri", "riu2")]
    maps.append(lbp_image(Xp[0], "uniform", P=8, R=3)[0])
    viz.show_images([Xp[0]] + maps, ["ảnh", "basic", "uniform", "ri", "riu2", "uniform (8,3)"],
                    ncols=6, figsize_per=2.0, save=OUT / "lbp_maps.png")

    # 6. Histogram lưới 7x7 (uniform)
    codes, n_bins = lbp_image(Xp[0], "uniform")
    feat = grid_histogram(codes, n_bins, (7, 7))
    fig, ax = plt.subplots(1, 2, figsize=(13, 3), gridspec_kw={"width_ratios": [1, 4]})
    ax[0].imshow(codes, cmap="gray")
    for k in np.linspace(0, codes.shape[0], 8)[1:-1]:
        ax[0].axhline(k, color="r", lw=0.6)
    for k in np.linspace(0, codes.shape[1], 8)[1:-1]:
        ax[0].axvline(k, color="r", lw=0.6)
    ax[0].set_title("Ảnh mã uniform, lưới 7×7"); ax[0].axis("off")
    ax[1].bar(np.arange(len(feat)), feat, width=1.0, color="0.4")
    ax[1].set_title(f"Vector đặc trưng: 49 ô × 59 bin = {len(feat)} chiều"); ax[1].set_xlim(0, len(feat))
    fig.tight_layout(); fig.savefig(OUT / "lbp_grid_histogram.png", dpi=150); plt.close(fig)

    # 7. Ảnh che khuất
    eyes = estimate_eye_position(Xp)
    ids = (0, 200)
    viz.show_images([Xp[k] for k in ids] + [occlude_dataset(Xp[k:k + 1], kind, 0, eyes)[0]
                                           for kind in KINDS for k in ids],
                    ["sạch"] * 2 + [kind for kind in KINDS for _ in ids], ncols=8, figsize_per=1.8,
                    save=OUT / "occlusion_examples.png")
    plt.close("all")

    # 8. Biểu đồ kết quả (nếu đã chạy thí nghiệm)
    for src_dir in ("lbp",):
        for name in ("lbp_variant_grid.png", "occlusion.png", "alignment_perturbed.png",
                     "alignment_perturbed_examples.png"):
            p = ROOT / "outputs" / src_dir / name
            if p.exists():  # luôn chép đè để biểu đồ theo kết quả mới nhất
                shutil.copy(p, OUT / name)

    # 9. LFW (tập kiểm chứng phụ): chỉ vẽ khi đã tải về data/raw/lfw_home
    if (ROOT / "data" / "raw" / "lfw_home").exists():
        Xl, yl, nl = data.load_lfw()
        idx = [np.flatnonzero(yl == c)[0] for c in range(8)]
        Xlp = preprocess_dataset(Xl, equalize=True, align=False)
        Xla, info_l = preprocess_dataset(Xl, equalize=True, align=True, return_info=True)
        viz.show_images([Xl[i] for i in idx] + [Xlp[i] for i in idx] + [Xla[i] for i in idx],
                        [nl[yl[i]].split()[-1] for i in idx] + ["cân bằng"] * 8
                        + ["căn chỉnh" if info_l["align_ok"][i] else "giữ nguyên" for i in idx],
                        ncols=8, save=OUT / "lfw_samples.png")
        plt.close("all")
        for src_dir, name, dst in (("lbp_lfw", "lbp_variant_grid.png", "lfw_variant_grid.png"),
                                   ("lbp_lfw", "occlusion.png", "lfw_occlusion.png")):
            q = ROOT / "outputs" / src_dir / name
            if q.exists():
                shutil.copy(q, OUT / dst)

    print("Đã ghi:", ", ".join(sorted(f.name for f in OUT.iterdir())))


if __name__ == "__main__":
    main()
