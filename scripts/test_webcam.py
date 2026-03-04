"""
Standalone real-time webcam sign language recogniser (no server required).

Press 'q' to quit.

Usage:
    python scripts/test_webcam.py
"""

import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    HandLandmarksConnections,
    drawing_styles,
    drawing_utils,
)
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CONFIDENCE_THRESHOLD,
    HAND_LANDMARKER_PATH,
    HAND_LANDMARKER_URL,
    LABEL_ENCODER_PATH,
    MP_MAX_NUM_HANDS,
    MP_MIN_DETECTION_CONFIDENCE,
    MP_MIN_TRACKING_CONFIDENCE,
    RF_MODEL_PATH,
    SCALER_PATH,
    SMOOTHING_WINDOW,
    TTS_DEBOUNCE_SECONDS,
)


def _ensure_model() -> None:
    if HAND_LANDMARKER_PATH.exists():
        return
    import urllib.request
    print(f"Downloading HandLandmarker model to {HAND_LANDMARKER_PATH} …")
    HAND_LANDMARKER_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH)
    print("Download complete.")


def normalize_landmarks(lm_list) -> np.ndarray:
    coords = np.array([[p.x, p.y, p.z] for p in lm_list], dtype=np.float32)
    coords -= coords[0]
    scale = np.max(np.abs(coords)) + 1e-6
    coords /= scale
    return coords.flatten()


def main() -> None:
    if not RF_MODEL_PATH.exists():
        print("Model not found. Run: python scripts/train_model.py")
        sys.exit(1)

    print("Loading model…")
    model  = joblib.load(RF_MODEL_PATH)
    le     = joblib.load(LABEL_ENCODER_PATH)
    scaler = joblib.load(SCALER_PATH)

    tts_engine = None
    try:
        import pyttsx3
        tts_engine = pyttsx3.init()
        tts_engine.setProperty("rate", 150)
        print("TTS enabled.")
    except Exception:
        print("TTS unavailable (pyttsx3 not installed or no audio device).")

    last_spoken: str = ""
    last_spoken_time: float = 0.0

    def speak(text: str) -> None:
        nonlocal last_spoken, last_spoken_time
        if tts_engine is None:
            return
        now = time.time()
        if text == last_spoken and now - last_spoken_time < TTS_DEBOUNCE_SECONDS:
            return
        last_spoken = text
        last_spoken_time = now
        tts_engine.say(text)
        tts_engine.runAndWait()

    _ensure_model()

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_LANDMARKER_PATH)),
        running_mode=VisionTaskRunningMode.VIDEO,
        num_hands=MP_MAX_NUM_HANDS,
        min_hand_detection_confidence=MP_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MP_MIN_TRACKING_CONFIDENCE,
    )
    landmarker = HandLandmarker.create_from_options(options)

    hand_connections = HandLandmarksConnections.HAND_CONNECTIONS
    mp_drawing       = drawing_utils
    mp_styles        = drawing_styles

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam.")
        sys.exit(1)

    prediction_buffer: deque[str] = deque(maxlen=SMOOTHING_WINDOW)
    current_label = ""
    current_conf  = 0.0

    print("Webcam running — press 'q' to quit.")

    start_time_ms = int(time.time() * 1000)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp_ms = int(time.time() * 1000) - start_time_ms
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = landmarker.detect_for_video(mp_image, timestamp_ms)

        hand_detected = False
        if result.hand_landmarks:
            hand_detected = True
            lm_list = result.hand_landmarks[0]

            mp_drawing.draw_landmarks(
                frame,
                lm_list,
                hand_connections,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )

            features   = normalize_landmarks(lm_list)
            features_s = scaler.transform([features])
            proba      = model.predict_proba(features_s)[0]
            idx        = int(np.argmax(proba))
            conf       = float(proba[idx])

            if conf >= CONFIDENCE_THRESHOLD:
                raw_label = le.inverse_transform([idx])[0]
                prediction_buffer.append(raw_label)
                smoothed_label = Counter(prediction_buffer).most_common(1)[0][0]
                current_label  = smoothed_label
                current_conf   = conf
                speak(smoothed_label)
            else:
                current_label = "?"
                current_conf  = conf

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 90), (w, h), (30, 30, 30), -1)

        if hand_detected and current_label:
            label_display = current_label if current_label != "?" else "Low confidence"
            cv2.putText(
                frame, label_display,
                (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 100), 3
            )
            cv2.putText(
                frame, f"{current_conf * 100:.1f}%",
                (w - 130, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 100), 2
            )
        else:
            cv2.putText(
                frame, "No hand detected",
                (20, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 100, 255), 2
            )

        cv2.putText(
            frame, "Sign Language Translator  |  press 'q' to quit",
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1
        )

        cv2.imshow("Sign Language Translator", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
