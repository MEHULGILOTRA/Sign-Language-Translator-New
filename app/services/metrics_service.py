from typing import List, Optional

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    REGISTRY,
    generate_latest,
)


def _counter(name: str, doc: str, labels: Optional[List[str]] = None) -> Counter:
    try:
        return Counter(name, doc, labels or [])
    except ValueError:
        return REGISTRY._names_to_collectors.get(name)  # type: ignore[return-value]


def _histogram(name: str, doc: str, labels: Optional[List[str]] = None, buckets=None) -> Histogram:
    kwargs = {"labelnames": labels or []}
    if buckets:
        kwargs["buckets"] = buckets
    try:
        return Histogram(name, doc, **kwargs)
    except ValueError:
        return REGISTRY._names_to_collectors.get(name)  # type: ignore[return-value]


def _gauge(name: str, doc: str) -> Gauge:
    try:
        return Gauge(name, doc)
    except ValueError:
        return REGISTRY._names_to_collectors.get(name)  # type: ignore[return-value]


PREDICTION_COUNTER      = _counter("slt_predictions_total",        "Total sign predictions made",                      ["label", "source"])
NO_HAND_COUNTER         = _counter("slt_no_hand_total",            "Total frames with no hand detected",               ["source"])
WORD_BOUNDARY_COUNTER   = _counter("slt_word_boundary_total",      "Total word boundary events emitted over WebSocket")
TRAINING_RUNS_COUNTER   = _counter("slt_training_runs_total",      "Total model training jobs started")
DATASET_DOWNLOAD_COUNTER= _counter("slt_dataset_downloads_total",  "Total dataset download jobs started")
AUDIO_EXPORT_COUNTER    = _counter("slt_audio_exports_total",      "Total /export/audio requests")
SPELL_CHECK_COUNTER     = _counter("slt_spell_checks_total",       "Total spell-correction requests")
NGRAM_SUGGEST_COUNTER   = _counter("slt_ngram_suggestions_total",  "Total n-gram suggestion requests")
BATCH_VIDEO_COUNTER     = _counter("slt_batch_video_total",        "Total batch video prediction jobs")

PREDICTION_LATENCY = _histogram(
    "slt_prediction_latency_seconds", "Frame prediction processing time",
    labels=["source"], buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
AUDIO_EXPORT_LATENCY = _histogram(
    "slt_audio_export_latency_seconds", "Audio export generation time",
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
)

WS_CONNECTIONS = _gauge("slt_ws_connections_active", "Active WebSocket connections")
MODEL_ACCURACY = _gauge("slt_model_accuracy",         "Loaded model test accuracy")
MODEL_LOADED   = _gauge("slt_model_loaded",            "1 if model is loaded, 0 otherwise")


def record_prediction(label: str, source: str, latency: float) -> None:
    if PREDICTION_COUNTER:
        PREDICTION_COUNTER.labels(label=label, source=source).inc()
    if PREDICTION_LATENCY:
        PREDICTION_LATENCY.labels(source=source).observe(latency)


def record_no_hand(source: str) -> None:
    if NO_HAND_COUNTER:
        NO_HAND_COUNTER.labels(source=source).inc()


def record_word_boundary() -> None:
    if WORD_BOUNDARY_COUNTER:
        WORD_BOUNDARY_COUNTER.inc()


def ws_connected() -> None:
    if WS_CONNECTIONS:
        WS_CONNECTIONS.inc()


def ws_disconnected() -> None:
    if WS_CONNECTIONS:
        WS_CONNECTIONS.dec()


def set_model_loaded(loaded: bool, accuracy: Optional[float] = None) -> None:
    if MODEL_LOADED:
        MODEL_LOADED.set(1 if loaded else 0)
    if accuracy is not None and MODEL_ACCURACY:
        MODEL_ACCURACY.set(accuracy)


def get_metrics_text() -> bytes:
    return generate_latest()


METRICS_CONTENT_TYPE: str = CONTENT_TYPE_LATEST
