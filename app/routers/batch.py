import asyncio
import tempfile
import time
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from pydantic import BaseModel

from app.services.classifier_service import get_classifier_service
from app.services.mediapipe_service import get_mediapipe_service
from app.services.metrics_service import BATCH_VIDEO_COUNTER

router = APIRouter(prefix="/batch", tags=["batch"])


class FramePrediction(BaseModel):
    frame_index: int
    timestamp_s: float
    hand_detected: bool
    label:      Optional[str]        = None
    confidence: Optional[float]      = None
    top3:       Optional[List[dict]] = None


class BatchTranscript(BaseModel):
    filename:          str
    total_frames:      int
    processed_frames:  int
    fps:               float
    duration_s:        float
    predictions:       List[FramePrediction]
    sentence:          str
    processing_time_s: float


def _process_video(video_path: str, frame_step: int) -> BatchTranscript:
    try:
        import cv2  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("opencv-python is required for batch processing.") from exc

    t0  = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mp_svc       = get_mediapipe_service()
    clf_svc      = get_classifier_service()

    predictions:    List[FramePrediction] = []
    sentence_parts: List[str]             = []
    last_label:     Optional[str]         = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            timestamp_s = round(frame_idx / fps, 3)
            features    = mp_svc.extract_landmarks(frame)

            if features is None:
                predictions.append(FramePrediction(
                    frame_index=frame_idx, timestamp_s=timestamp_s, hand_detected=False,
                ))
            else:
                result = clf_svc.predict(features)
                if result:
                    label = result.get("smoothed_label") or result.get("label")
                    if label and label != last_label:
                        sentence_parts.append(label)
                        last_label = label
                    predictions.append(FramePrediction(
                        frame_index=frame_idx, timestamp_s=timestamp_s,
                        hand_detected=True, label=label,
                        confidence=result.get("confidence"), top3=result.get("top3"),
                    ))
                else:
                    predictions.append(FramePrediction(
                        frame_index=frame_idx, timestamp_s=timestamp_s, hand_detected=True,
                    ))

        frame_idx += 1

    cap.release()

    return BatchTranscript(
        filename=Path(video_path).name,
        total_frames=total_frames,
        processed_frames=len(predictions),
        fps=round(fps, 2),
        duration_s=round(total_frames / fps, 3),
        predictions=predictions,
        sentence=" ".join(sentence_parts),
        processing_time_s=round(time.perf_counter() - t0, 3),
    )


@router.post("/video", response_model=BatchTranscript, summary="Batch-predict signs from a video file")
async def batch_predict_video(
    file:       UploadFile = File(..., description="Video file (mp4, avi, mov, webm)"),
    frame_step: int        = Query(5, ge=1, le=30, description="Process every Nth frame"),
):
    BATCH_VIDEO_COUNTER.inc()

    allowed_types = {"video/mp4", "video/avi", "video/quicktime", "video/webm", "application/octet-stream"}
    if file.content_type and file.content_type not in allowed_types:
        if not any(file.filename.lower().endswith(ext) for ext in (".mp4", ".avi", ".mov", ".webm", ".mkv")):
            raise HTTPException(status_code=415, detail=f"Unsupported file type: {file.content_type}")

    if not get_classifier_service().is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Run POST /train first.")

    suffix = Path(file.filename).suffix or ".mp4"
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}") from exc

    try:
        transcript = await asyncio.get_event_loop().run_in_executor(
            None, _process_video, tmp_path, frame_step
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass

    return transcript
