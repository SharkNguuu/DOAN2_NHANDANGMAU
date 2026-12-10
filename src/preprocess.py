"""[TV1] Tiền xử lý ảnh khuôn mặt.

Rubric 1 (1.0đ): chuyển xám, cân bằng sáng, chuẩn hoá kích thước, căn chỉnh khuôn mặt.
Ảnh vào/ra: mảng 2D float32 trong [0, 1].
"""
from __future__ import annotations

import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    """Ảnh màu (H, W, 3) RGB -> xám (H, W) theo Y = 0.299R + 0.587G + 0.114B. Ảnh xám giữ nguyên."""
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 2:
        return img
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


def equalize_hist(img: np.ndarray, n_bins: int = 256) -> np.ndarray:
    """TODO(TV1): Cân bằng histogram tự cài (không dùng cv2.equalizeHist).

    Gợi ý: lượng tử hoá về n_bins mức, tính histogram -> CDF -> chuẩn hoá CDF về [0,1] -> ánh xạ.
    """
    raise NotImplementedError("TV1: cài đặt equalize_hist")


def resize(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize về size = (W, H) bằng nội suy song tuyến (dùng PIL, không phải phần lõi)."""
    from PIL import Image
    pil = Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))
    return np.asarray(pil.resize(size, Image.BILINEAR), dtype=np.float32) / 255.0


def align_face(img: np.ndarray, out_size: tuple[int, int] = (92, 112)) -> np.ndarray:
    """TODO(TV1): Căn chỉnh khuôn mặt.

    Gợi ý: dùng Haar cascade của OpenCV (cv2.data.haarcascades) để tìm mặt và 2 mắt,
    xoay ảnh sao cho đường nối 2 mắt nằm ngang, cắt theo khung mặt rồi resize về out_size.
    Nếu không tìm thấy mắt: trả về ảnh resize (ghi nhận số ca thất bại để đưa vào báo cáo).
    """
    raise NotImplementedError("TV1: cài đặt align_face")


def preprocess_dataset(X: np.ndarray, size: tuple[int, int] | None = None,
                       equalize: bool = True, align: bool = False) -> np.ndarray:
    """Áp dụng chuỗi tiền xử lý cho cả tập X (N, H, W) hoặc (N, H, W, 3)."""
    out = []
    for img in X:
        img = to_gray(img)
        if align:
            img = align_face(img, out_size=size or (img.shape[1], img.shape[0]))
        elif size is not None:
            img = resize(img, size)
        if equalize:
            img = equalize_hist(img)
        out.append(img)
    return np.stack(out).astype(np.float32)
