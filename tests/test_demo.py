"""Test phần nhận dạng của demo webcam (không cần camera hay ảnh thật)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "demo"))
import webcam_demo as demo  # noqa: E402


def _args(**kw):
    return argparse.Namespace(**{"feature": "lbp", "threshold": None, "threshold_scale": 1.0, "verbose": False, **kw})


def test_threshold_separates_genuine_from_impostor():
    t, _, _ = demo.calibrate_threshold(np.array([0.1, 0.2, 0.3, np.inf]), np.array([0.8, 0.9, 1.0]))
    assert 0.3 <= t < 0.8


def test_loo_distances_by_hand():
    nn = demo.NearestNeighbor("euclidean").fit([[0.0], [1.0], [5.0], [7.0]], ["a", "a", "b", "b"])
    genuine, impostor = nn.loo_distances()
    assert np.allclose(genuine * nn.scale_, [1, 1, 2, 2])
    assert np.allclose(impostor * nn.scale_, [5, 4, 4, 6])


@pytest.mark.parametrize("feature", ["lbp", "pca", "lda", "lbp+pca"])
def test_known_accepted_strangers_rejected(faces, feature):
    X, y, _ = faces
    labels = np.array([f"p{c}" for c in y], dtype=object)
    labels[y == 5] = demo.STRANGER                      # một người lạ có trong tập học
    known, last = y < 6, np.arange(len(y)) % 10 >= 7    # 7 ảnh học mỗi người: không chia hết cho 5 fold
    model = demo.build_model(X[known & ~last], labels[known & ~last], _args(feature=feature))
    names = np.array([n for n, _ in demo.recognize(*model, list(X[(y < 5) & last]))])
    assert np.mean(names == labels[(y < 5) & last]) > 0.6
    assert not np.any((names != demo.UNKNOWN) & (names != labels[(y < 5) & last]))
    out = np.array([n for n, _ in demo.recognize(*model, list(X[y == 5]))])
    assert demo.STRANGER not in out                     # nhãn gộp "người lạ" không bao giờ hiện ra ngoài
    assert np.mean(out == demo.UNKNOWN) >= 0.8


def test_manual_threshold_zero_is_respected(faces):
    X, y, _ = faces
    assert demo.build_model(X, y.astype(str), _args(threshold=0.0))[2] == 0.0


def test_no_face_in_blank_frame():
    assert demo.face_boxes(np.full((240, 320), 128, np.uint8)) == []


def test_crop_face_at_image_border():
    crop = demo.crop_face(np.arange(100 * 120, dtype=np.uint8).reshape(100, 120), (0, 0, 60, 60))
    assert crop.shape == (demo.CROP_SIZE, demo.CROP_SIZE)


@pytest.mark.parametrize("folder", ["chua_co", "."])         # thư mục không tồn tại, thư mục rỗng
def test_missing_photos_gives_instructions(tmp_path, folder):
    with pytest.raises(SystemExit, match="--capture"):
        demo.load_training(_args(data=str(tmp_path / folder), strangers=0))
