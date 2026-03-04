from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import dep_classifier, dep_mediapipe, dep_tts
from app.models.request_models import PredictRequest
from app.models.response_models import LabelConfidence, PredictResponse
from app.services.classifier_service import ClassifierService
from app.services.mediapipe_service import MediaPipeService
from app.services.tts_service import TTSService

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse)
async def predict(
    req:    PredictRequest,
    mp_svc: MediaPipeService = Depends(dep_mediapipe),
    clf:    ClassifierService = Depends(dep_classifier),
    tts:    TTSService        = Depends(dep_tts),
) -> PredictResponse:
    if not clf.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Run scripts/train_model.py first.")

    features = mp_svc.extract_landmarks_from_b64(req.image)
    if features is None:
        return PredictResponse(hand_detected=False)

    result = clf.predict(features)
    if result is None:
        return PredictResponse(hand_detected=True)

    spoken = False
    if req.speak and result.get("smoothed_label"):
        tts.speak(result["smoothed_label"])
        spoken = True

    return PredictResponse(
        hand_detected=True,
        label=result["label"],
        smoothed_label=result["smoothed_label"],
        confidence=result["confidence"],
        top3=[LabelConfidence(label=i["label"], confidence=i["confidence"]) for i in result.get("top3", [])],
        spoken=spoken,
    )
