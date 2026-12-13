"""[TV1 – nâng cao] Demo nhận dạng khuôn mặt trực tiếp từ webcam.

Ba chế độ:
  1. Chụp ảnh cho một người (lưu vào data/raw/custom/<tên>/):
       python demo/webcam_demo.py --capture thong
     SPACE chụp 1 ảnh, A bật/tắt tự chụp (2 ảnh/giây), Q thoát. Nên chụp ~20 ảnh, đổi góc mặt,
     biểu cảm, ánh sáng, có/không kính.
  2. Nhận dạng trực tiếp:
       python demo/webcam_demo.py                         # train trên data/raw/custom
       python demo/webcam_demo.py --strangers 10          # thêm 10 người Olivetti làm "người lạ"
       python demo/webcam_demo.py --data olivetti         # chạy thử camera khi chưa có ảnh nhóm
                                                          # (ai cũng ra Unknown hoặc nhầm: chỉ để thử luồng)
     Q thoát, S lưu khung hình vào outputs/demo/.
  3. Đánh giá không cần camera (số liệu cho báo cáo, mục 6.4):
       python demo/webcam_demo.py --evaluate --data olivetti
     Chia người thành "đã biết" và "người lạ"; báo accuracy trên người đã biết và tỉ lệ
     nhận nhầm người lạ ở ngưỡng tự hiệu chỉnh.
  Ngoài ra --image a.jpg b.jpg chạy nhận dạng trên ảnh tĩnh và lưu ảnh có khung vào outputs/demo/.

Luồng mỗi khung hình (giống hệt lúc huấn luyện):
  Haar cascade tìm mặt -> cắt vùng mặt có lề -> preprocess.align_face (dò 2 mắt, phép đồng dạng)
  -> equalize_hist -> đặc trưng (mặc định LBP uniform lưới 7×7) -> 1-NN
  -> khoảng cách tới láng giềng gần nhất > ngưỡng thì "Unknown".

Ngưỡng hiệu chỉnh tự động trên tập train: với mỗi ảnh train, khoảng cách tới ảnh gần nhất cùng
người (genuine) và tới ảnh gần nhất của người khác (đóng vai người lạ). LBP dùng leave-one-out;
PCA/LDA học từ dữ liệu nên đo theo k fold (học trên k-1 fold, đo trên fold còn lại). Chọn ngưỡng làm
nhỏ nhất tổng (tỉ lệ genuine bị từ chối + tỉ lệ người khác bị nhận), rồi nhân --threshold-scale.
Có thể đặt tay bằng --threshold.

Olivetti đã được cắt và căn sẵn nên KHÔNG căn chỉnh lại (căn lại làm giảm accuracy, xem báo cáo
mục 6.2.3); ảnh tự chụp và ảnh webcam thì luôn căn chỉnh.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import data  # noqa: E402
from src.pipelines import make_pipeline  # noqa: E402
from src.preprocess import align_face, equalize_hist, resize, to_gray  # noqa: E402

FACE_SIZE = (64, 64)        # (W, H) ảnh mặt sau căn chỉnh, cùng cỡ Olivetti
CROP_SIZE = 200             # ảnh chụp được lưu dạng vùng mặt có lề, 200×200
CROP_MARGIN = 0.25          # lề quanh khung mặt Haar (tỉ lệ cạnh khung)
UNKNOWN = "Unknown"
STRANGER = "_nguoi_la"      # nhãn gộp cho người Olivetti thêm vào làm người lạ


# --------------------------------------------------------------------------- khoảng cách

def distances(A: np.ndarray, B: np.ndarray, metric: str) -> np.ndarray:
    """Ma trận khoảng cách (len(A), len(B)).

    Dùng pairwise_distances của src.classifiers khi đã cài; nếu chưa (khung TODO) thì tự tính
    bằng NumPy: chi2 = 0.5 * sum (a-b)^2 / (a+b), euclidean qua ||a||^2 + ||b||^2 - 2ab.
    """
    try:
        from src.classifiers import pairwise_distances
        return pairwise_distances(A, B, metric)
    except NotImplementedError:
        pass
    A = np.asarray(A, np.float64)
    B = np.asarray(B, np.float64)
    if metric == "chi2":
        D = np.empty((len(A), len(B)))
        for i, a in enumerate(A):
            D[i] = 0.5 * np.sum((a - B) ** 2 / (a + B + 1e-12), axis=1)
        return D
    if metric == "euclidean":
        d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0))
    raise ValueError(f"metric không hỗ trợ: {metric}")


class NearestNeighbor:
    """1-NN có trả khoảng cách, để gán "Unknown" theo ngưỡng.

    Với không gian học được (PCA/LDA, euclidean), khoảng cách được chia cho độ trải của tập train
    (căn trung bình bình phương khoảng cách tới tâm). Thang tọa độ LDA phụ thuộc số ảnh train
    (ma trận phân tán trong lớp là tổng, không phải trung bình), nên không chuẩn hoá thì ngưỡng
    hiệu chỉnh trên mô hình học từ một phần dữ liệu không dùng được cho mô hình cuối.
    """

    def __init__(self, metric: str = "chi2"):
        self.metric = metric

    def fit(self, X, y):
        self.X_ = np.asarray(X, np.float64)
        self.y_ = np.asarray(y)
        self.scale_ = 1.0
        if self.metric == "euclidean":
            spread = np.sqrt(np.mean(np.sum((self.X_ - self.X_.mean(0)) ** 2, axis=1)))
            self.scale_ = float(spread) if spread > 0 else 1.0
        return self

    def dist(self, X):
        return distances(X, self.X_, self.metric) / self.scale_

    def kneighbor(self, X):
        D = self.dist(X)
        idx = D.argmin(axis=1)
        return self.y_[idx], D[np.arange(len(D)), idx]

    def predict(self, X):
        return self.kneighbor(X)[0]

    def loo_distances(self):
        """Leave-one-out trên tập train: (genuine, impostor) cho từng ảnh.

        genuine  = khoảng cách tới ảnh gần nhất CÙNG người (bỏ chính nó),
        impostor = khoảng cách tới ảnh gần nhất của người KHÁC.
        """
        D = self.dist(self.X_)
        np.fill_diagonal(D, np.inf)
        same = self.y_[:, None] == self.y_[None, :]
        return np.where(same, D, np.inf).min(axis=1), np.where(same, np.inf, D).min(axis=1)


def calibrate_threshold(genuine, impostor):
    """Ngưỡng t làm nhỏ nhất P(genuine > t) + P(impostor <= t) trên tập train."""
    genuine = genuine[np.isfinite(genuine)]
    impostor = impostor[np.isfinite(impostor)]
    cands = np.unique(np.concatenate([genuine, impostor]))
    cost = [(genuine > t).mean() + (impostor <= t).mean() for t in cands]
    return float(cands[int(np.argmin(cost))]), genuine, impostor


# --------------------------------------------------------------------------- tiền xử lý

def face_boxes(gray_u8: np.ndarray, min_frac: float = 0.15):
    """Mọi khung mặt (x, y, w, h) trong khung hình, dò trên ảnh thu nhỏ cho nhanh."""
    import cv2
    scale = min(320 / max(gray_u8.shape), 1.0)
    small = cv2.resize(gray_u8, None, fx=scale, fy=scale) if scale < 1 else gray_u8
    side = int(min_frac * min(small.shape))
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    boxes = cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(side, side))
    return [tuple(int(v / scale) for v in b) for b in boxes]


def crop_face(gray: np.ndarray, box) -> np.ndarray:
    """Cắt vùng mặt có lề, đưa về CROP_SIZE × CROP_SIZE (mép ảnh được lặp lại)."""
    import cv2
    x, y, w, h = box
    m = int(CROP_MARGIN * w)
    padded = cv2.copyMakeBorder(gray, m, m, m, m, cv2.BORDER_REPLICATE)
    crop = padded[y:y + h + 2 * m, x:x + w + 2 * m]
    return cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def prepare(img: np.ndarray, align: bool = True):
    """Ảnh mặt (đã cắt) -> căn chỉnh theo mắt -> cân bằng histogram. Trả (ảnh, căn_được?)."""
    if not align:
        return equalize_hist(resize(to_gray(img), FACE_SIZE)), True
    aligned, ok = align_face(to_gray(img), FACE_SIZE, return_success=True)
    return equalize_hist(aligned), ok


# --------------------------------------------------------------------------- huấn luyện

def load_training(args):
    """Ảnh mặt đã tiền xử lý + nhãn tên. Bỏ ảnh tự chụp không dò được mắt (hình học khác hẳn)."""
    if args.data == "olivetti":
        X, y, names = data.load_dataset("olivetti")
        labels = np.array([f"olivetti_{names[i]}" for i in y])
    else:
        X, y, names = data.load_folder_dataset(args.data, size=(CROP_SIZE, CROP_SIZE))
        labels = np.array([names[i] for i in y])
    prepared = [prepare(im, align=args.data != "olivetti") for im in X]
    faces = np.stack([p[0] for p in prepared])
    ok = np.array([p[1] for p in prepared])
    if args.data != "olivetti":
        print(f"Căn chỉnh được {ok.sum()}/{len(ok)} ảnh tự chụp; bỏ {int((~ok).sum())} ảnh không dò được mắt.")
        faces, labels = faces[ok], labels[ok]
    for name, n in sorted(Counter(labels).items()):
        if n < 5:
            print(f"  Cảnh báo: {name} chỉ còn {n} ảnh, nên chụp thêm.")

    if args.strangers:
        Xo, yo, _ = data.load_dataset("olivetti")
        keep = yo >= len(np.unique(yo)) - args.strangers   # lấy người cuối danh sách Olivetti
        faces = np.concatenate([faces, np.stack([prepare(im)[0] for im in Xo[keep]])])
        labels = np.concatenate([labels, np.full(int(keep.sum()), STRANGER)])
    return faces, labels


def _pca_dim(feature, n_train, n_classes):
    """Số chiều PCA, cố định cho mọi mô hình (các fold hiệu chỉnh và mô hình cuối).

    PCA 50 và LBP+PCA 100 theo cấu hình của báo cáo. Với LDA: PCA trước LDA tối đa 100 chiều nhưng
    không quá nửa số bậc tự do trong lớp (N - C) của fold nhỏ nhất. Nếu sát N - C, ma trận phân
    tán trong lớp gần suy biến, LDA kéo giãn mạnh và khoảng cách giữa các mô hình không so được.
    """
    if feature == "lda":
        return max(1, min(100, (n_train - n_classes) // 2))
    return min({"pca": 50, "lbp+pca": 100}[feature], n_train - 1) if feature != "lbp" else None


def _make(feature, metric, pca_dim):
    nn = NearestNeighbor(metric)
    return make_pipeline(feature, nn, pca_dim=pca_dim), nn


def crossfit_distances(faces, labels, feature, metric, pca_dim, n_splits=5):
    """Khoảng cách (genuine, impostor) đo trên ảnh NẰM NGOÀI phần dữ liệu học phép chiếu.

    PCA/LDA học từ chính tập train nên trong không gian đó các ảnh train cùng người bị kéo sát
    nhau hơn hẳn ảnh mới (với LDA rất rõ). Leave-one-out trên không gian đã học vì thế cho ngưỡng
    quá nhỏ. Ở đây chia k fold: học pipeline trên k-1 fold, chiếu fold còn lại, đo khoảng cách
    tới ảnh gần nhất cùng người / khác người trong phần đã học.
    """
    genuine, impostor = np.full(len(faces), np.inf), np.full(len(faces), np.inf)
    for tr, te in data.stratified_kfold(labels, n_splits, random_state=0):
        pipe, nn = _make(feature, metric, pca_dim)
        pipe.fit(faces[tr], labels[tr])
        D = nn.dist(pipe.transform(faces[te]))
        same = labels[te][:, None] == nn.y_[None, :]
        genuine[te] = np.where(same, D, np.inf).min(axis=1)
        impostor[te] = np.where(same, np.inf, D).min(axis=1)
    return genuine, impostor


def build_model(faces, labels, args):
    metric = "chi2" if args.feature == "lbp" else "euclidean"
    min_count = min(np.unique(labels, return_counts=True)[1])
    n_splits = max(2, min(5, min_count))
    n_fold_train = len(faces) - int(np.ceil(len(faces) / n_splits))   # cỡ train nhỏ nhất của một fold
    pca_dim = _pca_dim(args.feature, n_fold_train, len(np.unique(labels)))
    try:
        pipe, nn = _make(args.feature, metric, pca_dim)
        pipe.fit(faces, labels)
    except NotImplementedError as e:
        sys.exit(f"Đặc trưng '{args.feature}' chưa dùng được ({e}). Dùng --feature lbp.")
    if args.feature == "lbp":
        # LBP không học gì từ dữ liệu: leave-one-out trên tập train là đủ và dùng hết dữ liệu.
        dist_pair = nn.loo_distances()
    else:
        dist_pair = crossfit_distances(faces, labels, args.feature, metric, pca_dim, n_splits)
    best, genuine, impostor = calibrate_threshold(*dist_pair)
    threshold = args.threshold or best * args.threshold_scale
    if args.verbose:
        print(f"Train: {len(faces)} ảnh, {len(set(labels))} nhãn, đặc trưng {args.feature} ({metric}). "
              f"Khoảng cách trung vị: cùng người {np.median(genuine):.3f}, người khác "
              f"{np.median(impostor):.3f}; ngưỡng Unknown = {threshold:.3f}")
    return pipe, nn, threshold


def recognize(pipe, nn, threshold, faces):
    """Trả danh sách (tên, khoảng cách) cho các ảnh mặt đã tiền xử lý."""
    names, dist = nn.kneighbor(pipe.transform(np.stack(faces)))
    return [(UNKNOWN if d > threshold or n == STRANGER else str(n), float(d))
            for n, d in zip(names, dist)]


# --------------------------------------------------------------------------- vẽ

def draw(frame, box, text, known):
    import cv2
    x, y, w, h = box
    color = (0, 200, 0) if known else (0, 0, 230)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.rectangle(frame, (x, y - 24), (x + max(w, 12 * len(text)), y), color, -1)
    cv2.putText(frame, text, (x + 4, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def open_camera(index):
    import cv2
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Không mở được camera {index}. Thử --camera 1.")
    return cap


# --------------------------------------------------------------------------- các chế độ

def run_capture(args):
    import cv2
    out_dir = ROOT / "data" / "raw" / "custom" / args.capture
    out_dir.mkdir(parents=True, exist_ok=True)
    count = len(list(out_dir.glob("*.png")))
    cap, auto, last = open_camera(args.camera), False, 0.0
    print(f"Lưu vào {out_dir} (đã có {count} ảnh). SPACE chụp, A tự chụp, Q thoát.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = face_boxes(gray)
        key = cv2.waitKey(1) & 0xFF
        box = max(boxes, key=lambda b: b[2] * b[3]) if boxes else None
        shoot = key == ord(" ") or (auto and time.time() - last > 0.5)
        if box is not None:
            crop = crop_face(gray, box)
            eyes_ok = prepare(crop.astype(np.float32) / 255)[1]
            if shoot and eyes_ok:
                count += 1
                cv2.imwrite(str(out_dir / f"{count:03d}.png"), crop)
                last = time.time()
            draw(frame, box, "mat OK" if eyes_ok else "chua thay 2 mat", eyes_ok)
        cv2.putText(frame, f"{args.capture}: {count} anh {'[AUTO]' if auto else ''}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Chup anh - SPACE/A/Q", frame)
        if key == ord("a"):
            auto = not auto
        if key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"Xong: {count} ảnh trong {out_dir}")


def run_live(args):
    import cv2
    pipe, nn, threshold = build_model(*load_training(args), args)
    cap = open_camera(args.camera)
    history = deque(maxlen=args.smooth)     # bỏ phiếu theo vài khung gần nhất, chống nhấp nháy
    save_dir = ROOT / "outputs" / "demo"
    t_prev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = sorted(face_boxes(gray), key=lambda b: -b[2] * b[3])[:args.max_faces]
        if boxes:
            faces = [prepare(crop_face(gray, b).astype(np.float32) / 255)[0] for b in boxes]
            results = recognize(pipe, nn, threshold, faces)
            history.append(results[0][0])
            for i, (box, (name, d)) in enumerate(zip(boxes, results)):
                if i == 0 and args.smooth > 1:
                    name = Counter(history).most_common(1)[0][0]
                draw(frame, box, f"{name} ({d:.2f})", name != UNKNOWN)
        else:
            history.clear()
        fps = 1.0 / max(time.time() - t_prev, 1e-6)
        t_prev = time.time()
        cv2.putText(frame, f"{args.feature} | nguong {threshold:.2f} | {fps:.0f} fps", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Nhan dang khuon mat - Q thoat, S luu", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            save_dir.mkdir(parents=True, exist_ok=True)
            path = save_dir / f"frame_{time.strftime('%H%M%S')}.png"
            cv2.imwrite(str(path), frame)
            print("Đã lưu", path)
        if key == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def run_images(args):
    import cv2
    pipe, nn, threshold = build_model(*load_training(args), args)
    save_dir = ROOT / "outputs" / "demo"
    save_dir.mkdir(parents=True, exist_ok=True)
    for path in args.image:
        frame = cv2.imread(path)
        if frame is None:
            print(f"Không đọc được {path}")
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = face_boxes(gray)
        if not boxes:
            print(f"{path}: không thấy mặt")
            continue
        faces = [prepare(crop_face(gray, b).astype(np.float32) / 255)[0] for b in boxes]
        for box, (name, d) in zip(boxes, recognize(pipe, nn, threshold, faces)):
            draw(frame, box, f"{name} ({d:.2f})", name != UNKNOWN)
            print(f"{path}: {name} (khoảng cách {d:.3f})")
        out = save_dir / f"{Path(path).stem}_nhan_dang.png"
        cv2.imwrite(str(out), frame)
        print("  ->", out)


def run_evaluate(args):
    """Mô phỏng tình huống demo: một số người đã đăng ký, một số người lạ chưa từng thấy.

    Người đã biết: mỗi người lấy n_train ảnh để train, phần còn lại để test.
    Người lạ: không có ảnh nào trong train, mọi ảnh dùng để test.
    Ngưỡng hiệu chỉnh chỉ từ train (leave-one-out), không nhìn tập test.
    """
    rng = np.random.default_rng(0)
    faces, labels = load_training(argparse.Namespace(**{**vars(args), "strangers": 0}))
    people = np.unique(labels)
    n_unknown = max(1, int(round(len(people) * args.unknown_frac)))
    rows = []
    for _ in range(args.repeats):
        perm = rng.permutation(people)
        unknown_people = set(perm[:n_unknown])
        tr, te = [], []
        for p in perm[n_unknown:]:
            idx = rng.permutation(np.flatnonzero(labels == p))
            tr += list(idx[:args.n_train])
            te += list(idx[args.n_train:])
        unk = np.flatnonzero(np.isin(labels, list(unknown_people)))
        pipe, nn, threshold = build_model(faces[tr], labels[tr], args)
        names_known = np.array([n for n, _ in recognize(pipe, nn, threshold, list(faces[te]))])
        names_unk = np.array([n for n, _ in recognize(pipe, nn, threshold, list(faces[unk]))])
        acc_closed = np.mean(nn.predict(pipe.transform(faces[te])) == labels[te])
        rows.append((acc_closed, np.mean(names_known == labels[te]),
                     np.mean(names_known == UNKNOWN), np.mean(names_unk != UNKNOWN)))
    r = np.array(rows)
    print(f"\n{args.repeats} lần chia ngẫu nhiên: {len(people) - n_unknown} người đã biết "
          f"({args.n_train} ảnh train/người), {n_unknown} người lạ, ngưỡng hệ số {args.threshold_scale}")
    for i, name in enumerate(["Accuracy (bỏ ngưỡng, chỉ chọn người gần nhất)",
                              "Nhận đúng người đã biết (có ngưỡng)",
                              "Người đã biết bị báo Unknown",
                              "Người lạ bị nhận nhầm là người quen"]):
        print(f"  {name:<48} {r[:, i].mean() * 100:5.1f}% ± {r[:, i].std() * 100:.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "custom"),
                    help="thư mục ảnh mỗi người một thư mục con, hoặc 'olivetti'")
    ap.add_argument("--feature", default="lbp", choices=["lbp", "pca", "lda", "lbp+pca"])
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--capture", metavar="TEN", help="chụp ảnh cho người TEN (tên không dấu)")
    ap.add_argument("--image", nargs="+", help="nhận dạng trên ảnh tĩnh thay vì webcam")
    ap.add_argument("--evaluate", action="store_true", help="đánh giá người quen / người lạ, không cần camera")
    ap.add_argument("--strangers", type=int, default=0, help="thêm N người Olivetti làm người lạ khi train")
    ap.add_argument("--threshold", type=float, default=None, help="ngưỡng khoảng cách Unknown đặt tay")
    ap.add_argument("--threshold-scale", type=float, default=1.0,
                    help="nhân ngưỡng tự hiệu chỉnh với hệ số này (tăng: ít báo Unknown hơn)")
    ap.add_argument("--smooth", type=int, default=5, help="bỏ phiếu trên N khung gần nhất")
    ap.add_argument("--max-faces", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=5, help="--evaluate: số ảnh train mỗi người")
    ap.add_argument("--unknown-frac", type=float, default=0.25, help="--evaluate: tỉ lệ người lạ")
    ap.add_argument("--repeats", type=int, default=10, help="--evaluate: số lần chia ngẫu nhiên")
    args = ap.parse_args()
    args.verbose = not args.evaluate

    if args.capture:
        run_capture(args)
    elif args.evaluate:
        run_evaluate(args)
    elif args.image:
        run_images(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
