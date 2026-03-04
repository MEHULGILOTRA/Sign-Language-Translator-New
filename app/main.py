from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.middleware.auth import APIKeyMiddleware
from app.routers import (
    audio, batch, dataset, health, history, metrics, predict, signs, training, websocket,
)
from app.services.classifier_service import get_classifier_service
from app.services.mediapipe_service import get_mediapipe_service
from app.services.metrics_service import set_model_loaded
from app.services.tts_service import get_tts_service

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[startup] Initialising MediaPipe Hands (two-hand mode)…")
    get_mediapipe_service()

    print("[startup] Loading classifier model…")
    clf = get_classifier_service()
    try:
        clf.load()
        model_type = clf.metadata.get("model_type", "unknown")
        test_acc   = clf.metadata.get("test_accuracy")
        print(f"[startup] Model loaded — {model_type}  test_acc={test_acc}")
        set_model_loaded(True, accuracy=test_acc)
    except FileNotFoundError as exc:
        print(f"[startup] ⚠ {exc}")
        print("[startup] Prediction endpoints will return 503 until model is trained.")
        set_model_loaded(False)

    print("[startup] Initialising TTS engine…")
    tts = get_tts_service()
    tts.init()
    print(f"[startup] TTS available: {tts.available}")

    yield

    print("[shutdown] Releasing MediaPipe resources…")
    get_mediapipe_service().close()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Sign Language Translator API",
        description=(
            "Real-time ASL sign language recognition via MediaPipe + ML.\n\n"
            "**Features:** 51 signs · Two-hand detection · Word boundaries · "
            "Spell correction · N-gram suggestions · Audio export · "
            "Sentence history · Batch video prediction · Prometheus metrics · "
            "PWA support · Quiz mode · Optional API key auth."
        ),
        version="3.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(APIKeyMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(websocket.router)
    app.include_router(training.router)
    app.include_router(dataset.router)
    app.include_router(signs.router)
    app.include_router(audio.router)
    app.include_router(history.router)
    app.include_router(metrics.router)
    app.include_router(batch.router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def root():
        index = STATIC_DIR / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return {"message": "Sign Language Translator API v3.0 is running."}

    return app


app = create_app()
