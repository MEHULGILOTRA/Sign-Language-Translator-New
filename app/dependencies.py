from app.services.classifier_service import ClassifierService, get_classifier_service
from app.services.mediapipe_service import MediaPipeService, get_mediapipe_service
from app.services.tts_service import TTSService, get_tts_service


def dep_mediapipe() -> MediaPipeService:
    return get_mediapipe_service()


def dep_classifier() -> ClassifierService:
    return get_classifier_service()


def dep_tts() -> TTSService:
    return get_tts_service()
