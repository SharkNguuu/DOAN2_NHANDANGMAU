import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def call_or_skip(fn, *args, **kwargs):
    """Gọi fn; nếu phần đó chưa được cài (NotImplementedError) thì đánh dấu test là skipped."""
    try:
        return fn(*args, **kwargs)
    except NotImplementedError as e:
        pytest.skip(f"Chưa cài: {e}")


@pytest.fixture(scope="session")
def faces():
    from src.data import make_synthetic_faces
    return make_synthetic_faces(n_classes=8, n_per_class=10, shape=(40, 32), random_state=0)
