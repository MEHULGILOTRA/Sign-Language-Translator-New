from __future__ import annotations

import json
from collections import Counter, deque
from typing import Optional

import joblib
import numpy as np

from app.config import (
    CONFIDENCE_THRESHOLD,
    LABEL_ENCODER_PATH,
    MODEL_METADATA_PATH,
    RF_MODEL_PATH,
    SCALER_PATH,
    SMOOTHING_WINDOW,
)


class ClassifierService:

    def __init__(self) -> None:
        self._model = None
        self._le = None
        self._scaler = None
        self._metadata: dict = {}
        self._smoothing_buffer: deque[str] = deque(maxlen=SMOOTHING_WINDOW)
        self._loaded = False

    def load(self) -> None:
        if not RF_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {RF_MODEL_PATH}. "
                "Run: python scripts/train_model.py"
            )
        self._model  = joblib.load(RF_MODEL_PATH)
        self._le     = joblib.load(LABEL_ENCODER_PATH)
        self._scaler = joblib.load(SCALER_PATH)
        if MODEL_METADATA_PATH.exists():
            with open(MODEL_METADATA_PATH) as fh:
                self._metadata = json.load(fh)
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def metadata(self) -> dict:
        return self._metadata

    @property
    def labels(self) -> list[str]:
        return list(self._le.classes_) if self._le else []

    def predict(self, features: np.ndarray) -> Optional[dict]:
        if not self._loaded:
            raise RuntimeError("ClassifierService not loaded. Call .load() first.")

        proba = self._model.predict_proba(self._scaler.transform([features]))[0]
        idx   = int(np.argmax(proba))
        conf  = float(proba[idx])

        if conf < CONFIDENCE_THRESHOLD:
            return None

        raw_label: str = self._le.inverse_transform([idx])[0]
        self._smoothing_buffer.append(raw_label)
        smoothed_label = Counter(self._smoothing_buffer).most_common(1)[0][0]

        top3_idx = np.argsort(proba)[-3:][::-1]
        top3 = [
            {
                "label": str(self._le.inverse_transform([i])[0]),
                "confidence": round(float(proba[i]), 4),
            }
            for i in top3_idx
        ]

        return {
            "label": raw_label,
            "smoothed_label": smoothed_label,
            "confidence": round(conf, 4),
            "top3": top3,
        }

    def reset_smoothing(self) -> None:
        self._smoothing_buffer.clear()


_classifier_instance: Optional[ClassifierService] = None


def get_classifier_service() -> ClassifierService:
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = ClassifierService()
    return _classifier_instance
