import numpy as np
import pytest


def test_classifier_not_loaded_by_default():
    from app.services.classifier_service import ClassifierService
    assert not ClassifierService().is_loaded


def test_predict_raises_when_not_loaded():
    from app.services.classifier_service import ClassifierService
    with pytest.raises(RuntimeError, match="not loaded"):
        ClassifierService().predict(np.zeros(63, dtype=np.float32))


def test_reset_smoothing_clears_buffer():
    from app.services.classifier_service import ClassifierService
    clf = ClassifierService()
    clf._smoothing_buffer.append("A")
    clf._smoothing_buffer.append("B")
    clf.reset_smoothing()
    assert len(clf._smoothing_buffer) == 0


def test_singleton_returns_same_instance():
    from app.services.classifier_service import get_classifier_service
    assert get_classifier_service() is get_classifier_service()
