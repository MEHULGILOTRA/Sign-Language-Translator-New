from fastapi import APIRouter, Depends

from app.dependencies import dep_classifier, dep_tts
from app.models.response_models import HealthResponse, ModelInfoResponse
from app.services.classifier_service import ClassifierService
from app.services.tts_service import TTSService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(
    clf: ClassifierService = Depends(dep_classifier),
    tts: TTSService        = Depends(dep_tts),
) -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=clf.is_loaded,
        tts_available=tts.available,
        supported_labels=clf.labels,
    )


@router.get("/model/info", response_model=ModelInfoResponse)
async def model_info(clf: ClassifierService = Depends(dep_classifier)) -> ModelInfoResponse:
    if not clf.is_loaded:
        return ModelInfoResponse(message="Model not loaded. Run train_model.py first.")
    meta = clf.metadata
    return ModelInfoResponse(
        model_type=meta.get("model_type"),
        val_accuracy=meta.get("val_accuracy"),
        test_accuracy=meta.get("test_accuracy"),
        n_labels=meta.get("n_labels"),
        labels=meta.get("labels"),
        trained_at=meta.get("trained_at"),
        n_train_samples=meta.get("n_train_samples"),
    )
