"""[TV3 – nâng cao] Demo nhận dạng khuôn mặt trực tiếp từ webcam.

Chạy:  python demo/webcam_demo.py --data data/raw/custom --feature lbp
       --data: thư mục ảnh tự chụp của nhóm (mỗi người một thư mục) hoặc 'olivetti' để chạy thử.
Luồng: huấn luyện pipeline trên toàn bộ dữ liệu -> mở webcam -> Haar cascade tìm mặt
       -> tiền xử lý giống lúc huấn luyện -> dự đoán + khoảng cách -> vẽ khung và tên.

Chụp ảnh huấn luyện (mỗi người ~20 ảnh, lưu vào data/raw/custom/<ten>/):
       python demo/webcam_demo.py --capture <ten>      # SPACE = chụp, q = thoát
       <ten> viết KHÔNG DẤU (OpenCV không vẽ được chữ có dấu).

Phím khi chạy nhận dạng:  q / ESC = thoát;  [ = hạ ngưỡng 10%;  ] = nâng ngưỡng 10%.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import preprocess  # noqa: E402
from src.data import IMG_EXTS, load_folder_dataset, load_olivetti  # noqa: E402
from src.pipelines import make_pipeline  # noqa: E402

FRAME_SIZE = (640, 480)   # (W, H) – kích thước khung hình khi chụp/đọc ảnh tự chụp


class _NoClassifier:
    """Bước cuối "rỗng" cho Pipeline: demo tự làm 1-NN (cần khoảng cách để gán Unknown)."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        raise RuntimeError("Demo dùng pipe.transform + 1-NN riêng, không gọi predict")


# ----------------------------- Chuẩn bị dữ liệu -----------------------------

def _prep_one(gray: np.ndarray, size: int):
    """Tiền xử lý MỘT ảnh xám [0,1] giống hệt cho ảnh huấn luyện và khung webcam.

    align_face (dò mặt, dò mắt, đưa 2 mắt về vị trí chuẩn) rồi equalize_hist.
    Trả về (ảnh (size, size), align_ok). align_ok = False nghĩa là không dò được mắt.
    """
    out, ok = preprocess.align_face(gray, (size, size), return_success=True)
    return preprocess.equalize_hist(out), ok


def load_training(data: str, size: int):
    """Trả về X (N, size, size), y (N,), names. Ảnh tự chụp: căn chỉnh từng ảnh bằng align_face."""
    if data == "olivetti":
        # Olivetti đã là ảnh mặt cắt sẵn 64x64: chỉ resize + cân bằng sáng (không dò mặt/mắt).
        X, y, names = load_olivetti()
        X = preprocess.preprocess_dataset(X, size=(size, size), equalize=True, align=False)
        return X, y, names

    root = Path(data)
    n_img = sum(1 for f in root.rglob("*") if f.suffix.lower() in IMG_EXTS) if root.is_dir() else 0
    if n_img == 0:
        raise SystemExit(f"Chưa có ảnh nào trong '{data}'. Chụp trước bằng:\n"
                         f"  python demo/webcam_demo.py --capture ten_khong_dau   (mỗi người ~20 ảnh)")
    try:
        X, y, names = load_folder_dataset(data)
    except ValueError as e:                  # ảnh nhiều kích thước (vd. chụp bằng điện thoại)
        if "kích thước" not in str(e):
            raise
        print(f"[!] Ảnh khác kích thước, resize hết về {FRAME_SIZE} (nên chụp bằng --capture).")
        X, y, names = load_folder_dataset(data, size=FRAME_SIZE)
    if len(names) < 2:
        print("[!] Mới có 1 người trong tập huấn luyện: demo sẽ gán mọi mặt quen/lạ chỉ dựa vào ngưỡng.")

    keep_X, keep_y = [], []
    for im, lab in zip(X, y):
        face, ok = _prep_one(preprocess.to_gray(im), size)
        if ok:                               # bỏ ảnh không dò được 2 mắt: lệch phân phối so với khung webcam
            keep_X.append(face)
            keep_y.append(lab)
    keep_y = np.asarray(keep_y, dtype=int)
    for i, n in enumerate(names):
        print(f"  {n}: dùng {(keep_y == i).sum()}/{(y == i).sum()} ảnh")
    if len(keep_X) == 0:
        raise SystemExit("Không ảnh nào dò được khuôn mặt + 2 mắt. Chụp lại: đủ sáng, nhìn thẳng camera.")
    return np.stack(keep_X).astype(np.float32), keep_y, names


def calibrate_threshold(F: np.ndarray, y: np.ndarray, percentile: float = 95.0, margin: float = 1.1):
    """Ngưỡng "Unknown" từ chính dữ liệu: với mỗi mẫu đã biết, khoảng cách tới mẫu CÙNG NGƯỜI gần nhất
    (loại chính nó). Ngưỡng = percentile-th của các khoảng cách đó × margin. Người lạ thường xa hơn mức này.
    """
    D = np.sqrt(np.maximum(((F[:, None, :] - F[None, :, :]) ** 2).sum(-1), 0.0))
    np.fill_diagonal(D, np.inf)
    d_same = []
    for i in range(len(F)):
        same = (y == y[i])
        same[i] = False
        if same.any():
            d_same.append(D[i, same].min())
    if not d_same:
        raise SystemExit("Mỗi người cần ≥ 2 ảnh để hiệu chỉnh ngưỡng (hoặc truyền --threshold).")
    return float(np.percentile(d_same, percentile) * margin)


def identify(F_train: np.ndarray, y_train: np.ndarray, names: list[str], z: np.ndarray, threshold: float):
    """1-NN trong không gian đặc trưng. Trả về (tên hoặc "Unknown", khoảng cách tới mẫu gần nhất)."""
    d = np.sqrt(((F_train - z) ** 2).sum(1))
    i = int(d.argmin())
    if d[i] > threshold or y_train[i] < 0:   # nhãn âm = mẫu "người lạ" (Olivetti)
        return "Unknown", float(d[i])
    return names[y_train[i]], float(d[i])


# ----------------------------- Chế độ chụp ảnh -----------------------------

def capture_photos(person: str, camera: int, out_root: str, n_target: int = 20):
    import cv2
    cap = _open_camera(camera)
    out_dir = Path(out_root) / person
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(list(out_dir.glob("*.png")))
    print(f"Chụp cho '{person}' -> {out_dir} (đã có {n}). SPACE = chụp, q = thoát.")
    print("Gợi ý: nhìn thẳng, đủ sáng, thay đổi nhẹ góc đầu/biểu cảm giữa các ảnh. KHÔNG đưa thư mục lên git.")
    msg, msg_color, msg_left = "", (0, 255, 255), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        box = preprocess.detect_face(gray)
        view = frame.copy()
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(view, f"{person}: {n}/{n_target}  (SPACE hoac s = chup, q = thoat)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if msg_left > 0:                              # thông báo ngắn trên màn hình (~1 giây)
            cv2.putText(view, msg, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, msg_color, 2)
            msg_left -= 1
        cv2.imshow("Capture", view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord(" "), ord("s")):
            if box is None:                           # không thấy mặt -> không lưu, nhưng báo cho người dùng biết
                msg, msg_color, msg_left = "KHONG THAY MAT - khong luu", (0, 0, 255), 30
            elif cv2.imwrite(str(out_dir / f"{n + 1:03d}.png"), frame):
                n += 1
                msg, msg_color, msg_left = f"DA CHUP #{n}", (0, 255, 0), 30
            else:
                msg, msg_color, msg_left = "LOI GHI FILE", (0, 0, 255), 60
        elif key in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"Xong: {n} ảnh trong {out_dir}")


def _open_camera(index: int):
    import cv2
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được camera {index}. Thử --camera 1, hoặc đóng ứng dụng khác đang dùng webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])
    return cap


# ----------------------------- Chương trình chính -----------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/custom")
    ap.add_argument("--feature", default="lda", choices=["lbp", "pca", "lda", "lbp+pca"])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--size", type=int, default=64, help="cạnh ảnh vuông sau tiền xử lý (Olivetti = 64)")
    ap.add_argument("--pca-dim", type=int, default=None)
    ap.add_argument("--lda-dim", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None, help="ngưỡng Unknown (mặc định: tự hiệu chỉnh)")
    ap.add_argument("--unknown-olivetti", action="store_true",
                    help="thêm ảnh Olivetti làm 'người lạ' vào tập tham chiếu")
    ap.add_argument("--capture", metavar="TEN", default=None, help="chế độ chụp ảnh cho người TEN rồi thoát")
    args = ap.parse_args()

    if args.capture:
        out_root = args.data if args.data != "olivetti" else "data/raw/custom"
        capture_photos(args.capture, args.camera, out_root)
        return

    import cv2

    # 1. Dữ liệu (tiền xử lý GIỐNG khung webcam: align_face + equalize_hist)
    X, y, names = load_training(args.data, args.size)
    if args.unknown_olivetti and args.data != "olivetti":
        Xo, _, _ = load_olivetti()
        Xo = preprocess.preprocess_dataset(Xo[::4], size=(args.size, args.size), equalize=True, align=False)
        X = np.concatenate([X, Xo])
        y = np.concatenate([y, -np.ones(len(Xo), dtype=int)])
        print(f"  + {len(Xo)} ảnh Olivetti làm 'người lạ'")

    # 2. Pipeline đặc trưng (bước cuối rỗng; dùng pipe.transform rồi 1-NN để có khoảng cách)
    pipe = make_pipeline(args.feature, _NoClassifier(), pca_dim=args.pca_dim, lda_dim=args.lda_dim).fit(X, y)
    F = pipe.transform(X)
    known = y >= 0
    thr = args.threshold if args.threshold is not None else calibrate_threshold(F[known], y[known])
    print(f"Đặc trưng: {args.feature}, {len(X)} mẫu, {len(names)} người, ngưỡng Unknown = {thr:.3f}")

    # 3-5. Webcam
    cap = _open_camera(args.camera)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        box = preprocess.detect_face(gray)
        text, color = "No face", (0, 0, 255)
        if box is not None:
            face, aligned = _prep_one(gray, args.size)
            if aligned:
                label, dist = identify(F, y, names, pipe.transform(face[None])[0], thr)
                text = f"{label} ({dist:.2f})"
                color = (0, 200, 0) if label != "Unknown" else (0, 165, 255)
            else:
                text, color = "Khong do duoc mat", (0, 255, 255)
            x0, y0, w, h = box
            cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), color, 2)
            cv2.putText(frame, text, (x0, max(20, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, f"{args.feature}  thr={thr:.2f}  ([ ] doi nguong, q thoat)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Face recognition demo", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("["):
            thr *= 0.9
        elif key == ord("]"):
            thr *= 1.1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
