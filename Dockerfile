# ─────────────────────────────────────────────────────────────────────────────
# Sign Language Translator — multi-stage Dockerfile
#
# Build:  docker build -t sign-lang-translator .
# Run:    docker run -p 8000:8000 sign-lang-translator
#
# Notes:
#  • Webcam (test_webcam.py) requires --device /dev/video0:/dev/video0
#    and a display; it is not intended to run inside a container.
#  • The web service (/ws/stream, /predict) works fully in Docker because
#    the browser sends frames — no server-side camera access needed.
#  • Set API_KEY env-var to enable authentication:
#      docker run -e API_KEY=mysecret -p 8000:8000 sign-lang-translator
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: dependency builder ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# System libraries needed by OpenCV / MediaPipe
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runtime image ────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="Sign Language Translator" \
      description="Real-time ASL sign language translator — FastAPI + MediaPipe"

# Runtime system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1 \
    espeak \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy project files
COPY config.py .
COPY app/ ./app/
COPY scripts/ ./scripts/

# Create required directories (data/models will be volume-mounted in production)
RUN mkdir -p data models landmarks logs exports

# Expose API port
EXPOSE 8000

# Environment defaults (override at runtime)
ENV HOST=0.0.0.0 \
    PORT=8000 \
    API_KEY="" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health')"

CMD ["sh", "-c", "python -m uvicorn app.main:app --host ${HOST} --port ${PORT}"]
