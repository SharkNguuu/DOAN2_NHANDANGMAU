"""[TV1 – nâng cao] Tạo ảnh che khuất giả lập để đánh giá độ bền của đặc trưng.

Các vị trí tính theo tỉ lệ ảnh, khớp với vị trí mắt chuẩn sau căn chỉnh (preprocess.EYE_Y, EYE_DIST).
Với ORL chưa căn chỉnh, mắt nằm khoảng 0.38–0.48 chiều cao – có thể chỉnh eye_y.
"""
from __future__ import annotations

import numpy as np

from .preprocess import EYE_DIST, EYE_Y

KINDS = ("glasses", "mask", "block")


def occlude_glasses(img: np.ndarray, eye_y: float = EYE_Y, eye_dist: float = EYE_DIST,
                    lens_w: float = 0.30, lens_h: float = 0.16, value: float = 0.05) -> np.ndarray:
    """Kính đen: 2 tròng chữ nhật tâm tại 2 mắt + gọng nối giữa."""
    out = np.array(img, dtype=np.float32, copy=True)
    H, W = out.shape
    cy = eye_y * H
    hh, hw = lens_h * H / 2, lens_w * W / 2
    for cx in (W / 2 - eye_dist * W / 2, W / 2 + eye_dist * W / 2):
        out[int(max(cy - hh, 0)):int(min(cy + hh, H)), int(max(cx - hw, 0)):int(min(cx + hw, W))] = value
    bridge = max(1, int(0.02 * H))
    out[int(cy - bridge):int(cy + bridge), int(W / 2 - eye_dist * W / 2):int(W / 2 + eye_dist * W / 2)] = value
    return out


def occlude_mask(img: np.ndarray, top: float = 0.62, side: float = 0.08, value: float = 0.85) -> np.ndarray:
    """Khẩu trang: vùng sáng che từ dưới mũi (top × H) tới cằm, bo hai bên theo hình thang."""
    out = np.array(img, dtype=np.float32, copy=True)
    H, W = out.shape
    y0 = int(top * H)
    for r in range(y0, H):
        t = (r - y0) / max(H - y0, 1)           # 0 ở mép trên -> 1 ở cằm
        inset = side + 0.12 * t                  # khẩu trang hẹp dần về phía cằm
        out[r, int(inset * W):int((1 - inset) * W)] = value
    return out


def occlude_block(img: np.ndarray, frac: float = 0.2, rng=None, value: float | None = None) -> np.ndarray:
    """Khối vuông diện tích frac × ảnh ở vị trí ngẫu nhiên; value=None -> nhiễu đều [0,1]."""
    rng = np.random.default_rng(rng)
    out = np.array(img, dtype=np.float32, copy=True)
    H, W = out.shape
    s = int(round(np.sqrt(frac * H * W)))
    s = min(s, H, W)
    y, x = rng.integers(0, H - s + 1), rng.integers(0, W - s + 1)
    out[y:y + s, x:x + s] = rng.random((s, s)) if value is None else value
    return out


def occlude_dataset(X: np.ndarray, kind: str, random_state: int = 0, eyes: dict | None = None,
                    **kwargs) -> np.ndarray:
    """Áp dụng một kiểu che khuất cho cả tập X (N, H, W).

    eyes: kết quả preprocess.estimate_eye_position(X) – đặt kính đúng vị trí mắt của tập dữ liệu,
          khẩu trang bắt đầu dưới mắt 0.30 × chiều cao (khoảng dưới mũi).
    """
    if kind == "glasses":
        if eyes is not None:
            kwargs = {"eye_y": eyes["eye_cy"], "eye_dist": eyes["eye_dist"], **kwargs}
        return np.stack([occlude_glasses(im, **kwargs) for im in X])
    if kind == "mask":
        if eyes is not None:
            kwargs = {"top": min(eyes["eye_cy"] + 0.30, 0.8), **kwargs}
        return np.stack([occlude_mask(im, **kwargs) for im in X])
    if kind == "block":
        rng = np.random.default_rng(random_state)
        return np.stack([occlude_block(im, rng=rng, **kwargs) for im in X])
    raise ValueError(f"kind không hợp lệ: {kind} (chọn trong {KINDS})")
