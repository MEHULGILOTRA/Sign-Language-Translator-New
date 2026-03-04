import asyncio
import json
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import WORD_BOUNDARY_SECONDS, WS_MAX_FPS
from app.services.classifier_service import ClassifierService, get_classifier_service
from app.services.mediapipe_service import MediaPipeService, get_mediapipe_service
from app.services.tts_service import TTSService, get_tts_service

router = APIRouter(tags=["websocket"])

_FRAME_INTERVAL = 1.0 / WS_MAX_FPS


@router.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    await websocket.accept()

    mp_svc: MediaPipeService = get_mediapipe_service()
    clf:    ClassifierService = get_classifier_service()
    tts:    TTSService        = get_tts_service()

    clf.reset_smoothing()

    last_predict_time = 0.0
    last_hand_time    = time.monotonic()
    boundary_emitted  = False

    try:
        while True:
            data = await websocket.receive_text()
            now  = time.monotonic()

            if now - last_predict_time < _FRAME_INTERVAL:
                await websocket.send_text(json.dumps({"hand_detected": False, "rate_limited": True}))
                continue
            last_predict_time = now

            response = await asyncio.get_event_loop().run_in_executor(
                None, _predict_frame, data, mp_svc, clf, tts
            )

            if response.get("hand_detected"):
                last_hand_time   = now
                boundary_emitted = False
                response["word_boundary"] = False
            else:
                silence = now - last_hand_time
                if silence >= WORD_BOUNDARY_SECONDS and not boundary_emitted:
                    response["word_boundary"] = True
                    boundary_emitted = True
                else:
                    response["word_boundary"] = False

            await websocket.send_text(json.dumps(response))

    except WebSocketDisconnect:
        clf.reset_smoothing()
    except Exception as exc:
        try:
            await websocket.send_text(json.dumps({"error": str(exc)}))
        except Exception:
            pass
        clf.reset_smoothing()


def _predict_frame(
    b64_frame: str,
    mp_svc:    MediaPipeService,
    clf:       ClassifierService,
    tts:       TTSService,
) -> dict:
    frame_data  = mp_svc.process_b64_full(b64_frame)
    hands_count = frame_data["hands_count"]
    features    = frame_data["primary_features"]
    hands_info  = frame_data["hands_info"]

    if hands_count == 0 or features is None:
        return {"hand_detected": False, "hands_count": 0}

    if not clf.is_loaded:
        return {"hand_detected": True, "hands_count": hands_count, "error": "Model not loaded"}

    result = clf.predict(features)
    if result is None:
        return {"hand_detected": True, "hands_count": hands_count, "low_confidence": True}

    smoothed = result.get("smoothed_label", result["label"])
    tts.speak(smoothed)

    return {
        "hand_detected":  True,
        "hands_count":    hands_count,
        "hands_info":     [{"label": h["label"]} for h in hands_info],
        "label":          result["label"],
        "smoothed_label": smoothed,
        "confidence":     result["confidence"],
        "top3":           result.get("top3", []),
    }
