"""Đánh giá demo webcam trên ảnh tự chụp của nhóm (bảng "Demo trên ảnh webcam của ba thành viên").

    python experiments/demo_team_eval.py [--data data/raw/custom] [--strangers 10]

Ảnh chụp liên tiếp gần như giống nhau nên không chia ngẫu nhiên:
  - Người đã đăng ký: chia ảnh mỗi người theo thứ tự chụp, học trên nửa đầu, kiểm thử trên nửa sau, rồi đổi vai.
  - Người lạ trước cùng camera: lần lượt bỏ hẳn một người khỏi tập học, kiểm thử trên mọi ảnh của người đó.
Trong mọi lần học đều thêm N người Olivetti làm người lạ, giống lệnh chạy demo thật (--strangers 10).
Ảnh khuôn mặt của nhóm không đưa lên git nên script chỉ chạy được trên máy có data/raw/custom.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "demo")]
for _stream in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from webcam_demo import STRANGER, UNKNOWN, build_model, load_training, recognize  # noqa: E402


def predict(faces, labels, train, test, args):
    pipe, nn, threshold = build_model(faces[train], labels[train], args)
    return np.array([name for name, _ in recognize(pipe, nn, threshold, list(faces[test]))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "custom"))
    ap.add_argument("--feature", default="lbp", choices=["lbp", "pca", "lda", "lbp+pca"])
    ap.add_argument("--strangers", type=int, default=10)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.9, 1.0, 1.1])
    args = ap.parse_args()
    args.threshold, args.verbose = None, False

    faces, labels = load_training(args)         # đã bỏ ảnh không dò được mắt, giữ thứ tự chụp
    stranger = np.flatnonzero(labels == STRANGER)
    people = [p for p in np.unique(labels) if p != STRANGER]
    first = np.concatenate([i[:len(i) // 2] for i in (np.flatnonzero(labels == p) for p in people)])
    team = np.flatnonzero(labels != STRANGER)
    second = np.setdiff1d(team, first)
    print(f"{len(team)} ảnh của {len(people)} thành viên, {args.strangers} người Olivetti làm người lạ khi học")

    print(f"{'hệ số':>6} {'đúng':>7} {'Unknown':>8} {'nhầm người':>11}   bỏ một người nhưng vẫn bị nhận nhầm")
    for args.threshold_scale in args.scales:
        pred, true = [], []
        for train, test in ((first, second), (second, first)):
            pred.append(predict(faces, labels, np.concatenate([train, stranger]), test, args))
            true.append(labels[test])
        pred, true = np.concatenate(pred), np.concatenate(true)
        ok, unknown = np.mean(pred == true), np.mean(pred == UNKNOWN)
        accepted = [np.mean(predict(faces, labels, np.flatnonzero(labels != p),
                                    np.flatnonzero(labels == p), args) != UNKNOWN) for p in people]
        print(f"{args.threshold_scale:>6} {ok:>7.1%} {unknown:>8.1%} {1 - ok - unknown:>11.1%}   "
              + ", ".join(f"{a:.0%}" for a in accepted))


if __name__ == "__main__":
    main()
