import sys
from unittest.mock import MagicMock, patch

import pytest


def _make_mp_mock():
    svc = MagicMock()
    svc.extract_landmarks.return_value = None
    svc.process_frame_full.return_value = {"hands_count": 0, "primary_features": None, "hands_info": []}
    svc.process_b64_full.return_value   = {"hands_count": 0, "primary_features": None, "hands_info": []}
    svc.is_closed = False
    svc.close.return_value = None
    return svc


def _make_tts_mock():
    svc = MagicMock()
    svc.available      = False
    svc.init.return_value  = None
    svc.speak.return_value = None
    return svc


_patches = [
    patch("app.services.mediapipe_service.get_mediapipe_service", return_value=_make_mp_mock()),
    patch("app.services.tts_service.get_tts_service",             return_value=_make_tts_mock()),
]


def pytest_configure(config):
    for p in _patches:
        p.start()


def pytest_unconfigure(config):
    for p in _patches:
        try:
            p.stop()
        except RuntimeError:
            pass
