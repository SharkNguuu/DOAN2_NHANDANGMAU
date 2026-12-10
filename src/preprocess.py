"""[TV1] Tiền xử lý ảnh khuôn mặt.

Rubric 1 (1.0đ): chuyển xám, cân bằng sáng, chuẩn hoá kích thước, căn chỉnh khuôn mặt.
Ảnh vào/ra: mảng 2D float32 trong [0, 1].

Phần tự cài: chuyển xám, cân bằng histogram, phép biến đổi đồng dạng căn chỉnh theo 2 mắt.
OpenCV chỉ dùng để phát hiện mặt/mắt (Haar cascade) và thực hiện warpAffine.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

# Vị trí chuẩn của 2 mắt trong ảnh đầu ra (tỉ lệ theo chiều rộng / chiều cao)
EYE_Y = 0.40      # độ cao đường nối 2 mắt
EYE_DIST = 0.42   # khoảng cách 2 mắt / chiều rộng ảnh


def _as_float01(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    return img / 255.0 if img.max(initial=0) > 1.0 else img


def to_gray(img: np.ndarray) -> np.ndarray:
    """Ảnh màu (H, W, 3) RGB -> xám (H, W) theo Y = 0.299R + 0.587G + 0.114B. Ảnh xám giữ nguyên."""
    img = _as_float01(img)
    if img.ndim == 2:
        return img
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


def equalize_hist(img: np.ndarray, n_bins: int = 256) -> np.ndarray:
    """Cân bằng histogram (tự cài).

    1. Lượng tử hoá ảnh [0,1] về n_bins mức: q = round(I * (L-1))
    2. h(k) = số điểm ảnh có mức k;  cdf(k) = sum_{j<=k} h(j)
    3. Ánh xạ: T(k) = (cdf(k) - cdf_min) / (N - cdf_min)   (cdf_min = cdf tại mức nhỏ nhất xuất hiện)
    Kết quả khớp cv2.equalizeHist sai khác tối đa 1 mức xám.
    """
    img = np.asarray(img, dtype=np.float64)
    q = np.clip(np.round(img * (n_bins - 1)), 0, n_bins - 1).astype(np.int64)
    hist = np.bincount(q.ravel(), minlength=n_bins)
    cdf = np.cumsum(hist)
    cdf_min = cdf[np.flatnonzero(hist)[0]]
    total = q.size
    if total == cdf_min:           # ảnh hằng: không có gì để kéo giãn
        return img.astype(np.float32)
    lut = np.clip((cdf - cdf_min) / (total - cdf_min), 0.0, 1.0)
    return lut[q].astype(np.float32)


def resize(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize về size = (W, H) bằng nội suy song tuyến (dùng PIL, không phải phần lõi)."""
    from PIL import Image
    pil = Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))
    return np.asarray(pil.resize(size, Image.BILINEAR), dtype=np.float32) / 255.0


# ------------------------------- Căn chỉnh -------------------------------

@lru_cache(maxsize=None)
def _cascade(name: str):
    import cv2
    clf = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    if clf.empty():
        raise RuntimeError(f"Không nạp được Haar cascade {name}")
    return clf


def _to_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(img) * 255, 0, 255).astype(np.uint8)


def detect_face(img: np.ndarray):
    """Trả về hộp (x, y, w, h) của khuôn mặt lớn nhất, hoặc None."""
    u8 = _to_u8(img)
    side = max(16, min(u8.shape) // 4)
    faces = _cascade("haarcascade_frontalface_default.xml").detectMultiScale(
        u8, scaleFactor=1.1, minNeighbors=5, minSize=(side, side))
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


def detect_eyes(img: np.ndarray, face_box=None):
    """Tìm 2 mắt trong 60% phía trên của khuôn mặt (hoặc cả ảnh nếu không có face_box).

    Trả về ((x_trái, y_trái), (x_phải, y_phải)) theo toạ độ ảnh, hoặc None.
    Chọn cặp ứng viên: cách nhau ngang ≥ 20% bề rộng, lệch dọc ≤ 15% chiều cao, tổng diện tích lớn nhất.
    """
    import cv2
    u8 = _to_u8(img)
    H, W = u8.shape
    x, y, w, h = face_box if face_box is not None else (0, 0, W, H)
    roi = u8[y:y + int(0.6 * h), x:x + w]
    # Haar cascade mắt kém với ảnh nhỏ (ví dụ 64×64): phóng to vùng tìm kiếm tới bề rộng ≥ 200 px
    k = max(1, int(np.ceil(200 / max(w, 1))))
    if k > 1:
        roi = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    side = max(6, k * w // 10)
    cands = []
    for name in ("haarcascade_eye.xml", "haarcascade_eye_tree_eyeglasses.xml"):
        eyes = _cascade(name).detectMultiScale(roi, scaleFactor=1.05, minNeighbors=3,
                                               minSize=(side, side))
        cands = [(x + (ex + ew / 2) / k, y + (ey + eh / 2) / k, ew * eh) for ex, ey, ew, eh in eyes]
        if len(cands) >= 2:
            break
    best, best_area = None, -1.0
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            a, b = sorted([cands[i], cands[j]], key=lambda c: c[0])
            if b[0] - a[0] < 0.2 * w or abs(b[1] - a[1]) > 0.15 * h:
                continue
            if a[2] + b[2] > best_area:
                best, best_area = ((a[0], a[1]), (b[0], b[1])), a[2] + b[2]
    return best


def align_by_eyes(img: np.ndarray, left_eye, right_eye, out_size: tuple[int, int] = (92, 112),
                  eye_y: float = EYE_Y, eye_dist: float = EYE_DIST, eye_x: float = 0.5) -> np.ndarray:
    """Phép biến đổi đồng dạng (xoay + co giãn + tịnh tiến) đưa 2 mắt về vị trí chuẩn.

    góc   θ = atan2(y_R - y_L, x_R - x_L)          -> xoay -θ để đường nối 2 mắt nằm ngang
    tỉ lệ s = eye_dist * W_out / ||R - L||
    tâm   c = (L + R) / 2  được đưa tới (eye_x * W_out, eye_y * H_out)
    M = [[s cosθ,  s sinθ, tx], [-s sinθ, s cosθ, ty]]  (dạng của cv2.getRotationMatrix2D)
    """
    import cv2
    W, H = out_size
    (lx, ly), (rx, ry) = left_eye, right_eye
    theta = np.arctan2(ry - ly, rx - lx)
    s = eye_dist * W / max(np.hypot(rx - lx, ry - ly), 1e-6)
    cx, cy = (lx + rx) / 2.0, (ly + ry) / 2.0
    a, b = s * np.cos(theta), s * np.sin(theta)
    M = np.array([[a, b, (1 - a) * cx - b * cy],
                  [-b, a, b * cx + (1 - a) * cy]], dtype=np.float64)
    M[0, 2] += eye_x * W - cx
    M[1, 2] += eye_y * H - cy
    out = cv2.warpAffine(np.asarray(img, np.float32), M, (W, H),
                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 1).astype(np.float32)


def align_face(img: np.ndarray, out_size: tuple[int, int] = (92, 112), return_success: bool = False):
    """Căn chỉnh khuôn mặt: phát hiện mặt -> phát hiện 2 mắt -> align_by_eyes.

    Không tìm được 2 mắt: cắt theo khung mặt (nếu có) rồi resize; success = False.
    """
    face = detect_face(img)
    eyes = detect_eyes(img, face)
    if eyes is not None:
        out, ok = align_by_eyes(img, eyes[0], eyes[1], out_size), True
    else:
        if face is not None:
            x, y, w, h = face
            img = img[y:y + h, x:x + w]
        out, ok = resize(img, out_size), False
    return (out, ok) if return_success else out


def _eye_geometry(eyes, W: int, H: int):
    """(tâm x / W, tâm y / H, khoảng cách / W, góc nghiêng độ) của một cặp mắt."""
    (lx, ly), (rx, ry) = eyes
    return ((lx + rx) / 2 / W, (ly + ry) / 2 / H, np.hypot(rx - lx, ry - ly) / W,
            np.degrees(np.arctan2(ry - ly, rx - lx)))


def estimate_eye_position(X: np.ndarray):
    """Vị trí mắt điển hình của tập dữ liệu (trung vị trên các ảnh dò được mắt).

    Trả về dict {"eye_cx", "eye_cy", "eye_dist"} theo tỉ lệ ảnh, hoặc None nếu dò được < 3 ảnh.
    Dùng để đặt kính / khẩu trang giả đúng chỗ (src.occlusion).
    """
    H, W = np.asarray(X[0]).shape[:2]
    geo = [_eye_geometry(e, W, H) for e in (detect_eyes(to_gray(im), detect_face(to_gray(im))) for im in X)
           if e is not None]
    if len(geo) < 3:
        return None
    cx, cy, dist = np.median(np.array(geo)[:, :3], axis=0)
    return {"eye_cx": float(cx), "eye_cy": float(cy), "eye_dist": float(dist)}


def align_dataset(X: np.ndarray, out_size: tuple[int, int] | None = None,
                  max_tilt: float = 20.0, dist_tol: float = 0.25, center_tol: float = 0.12):
    """Căn chỉnh cả tập, vị trí mắt chuẩn lấy theo trung vị của chính tập dữ liệu.

    Phù hợp với ảnh đã cắt sát mặt (ORL/Olivetti): căn chỉnh chỉ là chỉnh nhỏ (xoay, co giãn, dịch)
    quanh vị trí mắt điển hình, không kéo ảnh tạo vệt ở mép.
    Bước 1: dò mắt mọi ảnh.  Bước 2: trung vị (tâm, khoảng cách) trên các ảnh dò được.
    Bước 3: loại cặp mắt bất thường (nghiêng > max_tilt, khoảng cách lệch > dist_tol, tâm lệch > center_tol)
            -> giữ nguyên ảnh (chỉ resize).  Bước 4: align_by_eyes về vị trí trung vị.
    Trả về (X_aligned, info).
    """
    X = [to_gray(im) for im in X]
    H, W = X[0].shape
    out_size = out_size or (W, H)
    eyes = [detect_eyes(im, detect_face(im)) for im in X]
    geo = np.array([_eye_geometry(e, W, H) if e is not None else (np.nan,) * 4 for e in eyes])
    found = ~np.isnan(geo[:, 0])
    if found.sum() < 3:
        return np.stack([resize(im, out_size) for im in X]), {
            "align_ok": np.zeros(len(X), bool), "n_detected": int(found.sum()), "n_align_fail": len(X)}
    cx, cy, dist = np.median(geo[found, :3], axis=0)
    ok = (found
          & (np.abs(geo[:, 3]) <= max_tilt)
          & (np.abs(geo[:, 2] / dist - 1) <= dist_tol)
          & (np.hypot(geo[:, 0] - cx, geo[:, 1] - cy) <= center_tol))
    out = []
    for im, e, good in zip(X, eyes, ok):
        if good:
            out.append(align_by_eyes(im, e[0], e[1], out_size, eye_y=cy, eye_dist=dist, eye_x=cx))
        else:
            out.append(resize(im, out_size))
    info = {"align_ok": ok, "n_detected": int(found.sum()), "n_align_fail": int((~ok).sum()),
            "canonical": {"eye_cx": float(cx), "eye_cy": float(cy), "eye_dist": float(dist)}}
    return np.stack(out).astype(np.float32), info


def preprocess_dataset(X: np.ndarray, size: tuple[int, int] | None = None,
                       equalize: bool = True, align: bool = False, return_info: bool = False):
    """Áp dụng chuỗi tiền xử lý cho cả tập X (N, H, W) hoặc (N, H, W, 3).

    Thứ tự: xám -> (căn chỉnh theo trung vị tập dữ liệu | resize) -> cân bằng histogram.
    return_info=True: trả thêm dict {"align_ok": bool (N,), "n_align_fail": int, ...}.
    """
    if align:
        Xs, info = align_dataset(X, out_size=size)
    else:
        Xs = np.stack([resize(to_gray(im), size) if size is not None else to_gray(im) for im in X])
        info = {"align_ok": np.ones(len(Xs), bool), "n_align_fail": 0}
    Xp = np.stack([equalize_hist(im) for im in Xs]) if equalize else Xs
    Xp = Xp.astype(np.float32)
    return (Xp, info) if return_info else Xp
