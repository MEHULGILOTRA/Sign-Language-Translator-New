import importlib
import os
import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    with patch.dict(os.environ, {"API_KEY": ""}, clear=False):
        for mod in ["config", "app.config", "app.middleware.auth", "app.main"]:
            if mod in sys.modules:
                importlib.reload(sys.modules[mod])
        from app.main import create_app  # noqa: PLC0415
        app = create_app()
        with TestClient(app) as c:
            yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert "tts_available" in data
    assert "supported_labels" in data


def test_model_info_endpoint(client):
    resp = client.get("/model/info")
    assert resp.status_code == 200
    data = resp.json()
    assert "message" in data or "model_type" in data


def test_predict_returns_503_or_200(client):
    import base64
    import io
    from PIL import Image

    img = Image.new("RGB", (64, 64), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    resp = client.post("/predict", json={"image": b64, "speak": False})
    assert resp.status_code in (200, 503)


def test_root_serves_html(client):
    resp = client.get("/")
    assert resp.status_code == 200


def test_train_endpoint_starts_job(client):
    resp = client.post("/train")
    assert resp.status_code == 200
    data = resp.json()
    assert "job_id" in data
    assert data["status"] == "started"


def test_train_status_returns_info(client):
    job_id = client.post("/train").json()["job_id"]
    resp   = client.get(f"/train/status/{job_id}")
    assert resp.status_code == 200
    assert resp.json()["status"] in ("running", "done", "failed")


def test_train_status_404_for_unknown(client):
    assert client.get("/train/status/nonexistent-job-id").status_code == 404


def test_dataset_download_starts_job(client):
    resp = client.post("/dataset/download")
    assert resp.status_code == 200
    assert "job_id" in resp.json()


def test_dataset_status_404_for_unknown(client):
    assert client.get("/dataset/status/nonexistent-job-id").status_code == 404
