import numpy as np
import pytest


def test_normalize_produces_correct_shape():
    from app.services.mediapipe_service import MediaPipeService
    result = MediaPipeService._normalise(np.random.rand(21, 3).astype(np.float32))
    assert result.shape == (63,)


def test_normalize_wrist_relative():
    from app.services.mediapipe_service import MediaPipeService
    result = MediaPipeService._normalise(np.random.rand(21, 3).astype(np.float32))
    np.testing.assert_allclose(result[:3], [0.0, 0.0, 0.0], atol=1e-5)


def test_normalize_scale_bounded():
    from app.services.mediapipe_service import MediaPipeService
    for _ in range(20):
        result = MediaPipeService._normalise(np.random.rand(21, 3).astype(np.float32))
        assert np.max(np.abs(result)) <= 1.0 + 1e-5


@pytest.mark.skip(reason="Requires mediapipe runtime (may crash in headless env)")
def test_singleton_returns_same_instance():
    from app.services.mediapipe_service import get_mediapipe_service
    assert get_mediapipe_service() is get_mediapipe_service()
