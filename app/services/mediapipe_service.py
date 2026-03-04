from __future__ import annotations

import base64
import urllib.request
from typing import Optional

import numpy as np

from app.config import (
    HAND_LANDMARKER_PATH,
    HAND_LANDMARKER_URL,
    MP_MAX_NUM_HANDS,
    MP_MIN_DETECTION_CONFIDENCE,
    MP_MIN_TRACKING_CONFIDENCE,
)


def _ensure_model() -> None:
    if HAND_LANDMARKER_PATH.exists():
        return
    import logging
    logging.getLogger(__name__).info("Downloading HandLandmarker model …")
    HAND_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH)


class MediaPipeService:

    def __init__(self) -> None:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python.core.base_options import BaseOptions
        from mediapipe.tasks.python.vision import (
            HandLandmarker,
            HandLandmarkerOptions,
            HandLandmarksConnections,
            drawing_styles,
            drawing_utils,
        )
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

        _ensure_model()

        self._cv2 = cv2
        self._mp  = mp
        self._mp_drawing        = drawing_utils
        self._mp_drawing_styles = drawing_styles
        self._hand_connections  = HandLandmarksConnections.HAND_CONNECTIONS

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_LANDMARKER_PATH)),
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=MP_MAX_NUM_HANDS,
            min_hand_detection_confidence=MP_MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MP_MIN_TRACKING_CONFIDENCE,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def extract_landmarks(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        cv2 = self._cv2
        mp  = self._mp
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.hand_landmarks:
            return None
        coords = np.array(
            [[p.x, p.y, p.z] for p in result.hand_landmarks[0]],
            dtype=np.float32,
        )
        return self._normalise(coords)

    def extract_landmarks_from_b64(self, b64_jpeg: str) -> Optional[np.ndarray]:
        cv2   = self._cv2
        arr   = np.frombuffer(base64.b64decode(b64_jpeg), dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return None if frame is None else self.extract_landmarks(frame)

    def process_frame_full(self, frame_bgr: np.ndarray) -> dict:
        cv2 = self._cv2
        mp  = self._mp
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.hand_landmarks:
            return {"hands_count": 0, "primary_features": None, "hands_info": []}

        hands_info = []
        for i, lm_list in enumerate(result.hand_landmarks):
            coords     = np.array([[p.x, p.y, p.z] for p in lm_list], dtype=np.float32)
            hand_label = "Unknown"
            if result.handedness and i < len(result.handedness):
                hand_label = result.handedness[i][0].display_name
            hands_info.append({"label": hand_label, "features": self._normalise(coords)})

        return {
            "hands_count":      len(hands_info),
            "primary_features": hands_info[0]["features"],
            "hands_info":       hands_info,
        }

    def process_b64_full(self, b64_jpeg: str) -> dict:
        cv2   = self._cv2
        arr   = np.frombuffer(base64.b64decode(b64_jpeg), dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return {"hands_count": 0, "primary_features": None, "hands_info": []}
        return self.process_frame_full(frame)

    def annotate_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        cv2 = self._cv2
        mp  = self._mp
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = self._landmarker.detect(mp_image)
        annotated = frame_bgr.copy()
        if result.hand_landmarks:
            for lm_list in result.hand_landmarks:
                self._mp_drawing.draw_landmarks(
                    annotated,
                    lm_list,
                    self._hand_connections,
                    self._mp_drawing_styles.get_default_hand_landmarks_style(),
                    self._mp_drawing_styles.get_default_hand_connections_style(),
                )
        return annotated

    def close(self) -> None:
        self._landmarker.close()

    @staticmethod
    def _normalise(coords: np.ndarray) -> np.ndarray:
        coords = coords - coords[0]
        scale  = float(np.max(np.abs(coords))) + 1e-6
        return (coords / scale).flatten()


_service_instance: Optional[MediaPipeService] = None


def get_mediapipe_service() -> MediaPipeService:
    global _service_instance
    if _service_instance is None:
        _service_instance = MediaPipeService()
    return _service_instance
