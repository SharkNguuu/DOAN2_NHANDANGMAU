"""[TV1 – nâng cao] Demo nhận dạng khuôn mặt trực tiếp từ webcam.

Chạy:  python demo/webcam_demo.py --data data/raw/custom --feature lbp
       --data: thư mục ảnh tự chụp của nhóm (mỗi người một thư mục) hoặc 'olivetti' để chạy thử.
Luồng: huấn luyện pipeline trên toàn bộ dữ liệu -> mở webcam -> Haar cascade tìm mặt
       -> tiền xử lý giống lúc huấn luyện -> dự đoán + khoảng cách -> vẽ khung và tên.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/custom")
    ap.add_argument("--feature", default="lda", choices=["lbp", "pca", "lda", "lbp+pca"])
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    # TODO(TV1):
    # 1. X, y, names = load_dataset('olivetti') nếu args.data == 'olivetti', ngược lại load_folder_dataset(args.data)
    #    X = preprocess_dataset(X, size=..., equalize=True, align=True)   # ảnh tự chụp: bật căn chỉnh
    # 2. pipe = make_pipeline(args.feature, KNNClassifier(k=1, ...)).fit(X, y)
    # 3. cap = cv2.VideoCapture(args.camera); detector = cv2.CascadeClassifier(...)
    # 4. Vòng lặp: phát hiện mặt -> preprocess.align_face -> equalize_hist -> pipe.predict -> nếu khoảng cách > ngưỡng thì "Unknown"
    # 5. Nhấn 'q' để thoát
    raise NotImplementedError("TV1: cài đặt demo webcam")


if __name__ == "__main__":
    main()
