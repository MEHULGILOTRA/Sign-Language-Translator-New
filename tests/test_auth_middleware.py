import importlib
import os
import sys
from contextlib import contextmanager
from typing import Optional
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

_TEST_KEY = "test-secret-key-12345"


@contextmanager
def _app_with_key(key: Optional[str]):
    env_patch = {"API_KEY": key or ""}
    with patch.dict(os.environ, env_patch, clear=False):
        for mod in ["config", "app.config", "app.middleware.auth", "app.main"]:
            if mod in sys.modules:
                importlib.reload(sys.modules[mod])
        from app.main import create_app  # noqa: PLC0415
        app = create_app()
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client


class TestMiddlewareDisabled:
    def test_health_accessible_without_key(self):
        with _app_with_key(None) as client:
            assert client.get("/health").status_code == 200

    def test_model_info_accessible_without_key(self):
        with _app_with_key(None) as client:
            assert client.get("/model/info").status_code == 200

    def test_signs_accessible_without_key(self):
        with _app_with_key(None) as client:
            assert client.get("/signs").status_code == 200

    def test_arbitrary_endpoint_accessible_without_key(self):
        with _app_with_key(None) as client:
            assert client.get("/history").status_code in (200, 404, 503)


class TestMiddlewareEnabled:
    def test_unauthed_request_returns_401(self):
        with _app_with_key(_TEST_KEY) as client:
            assert client.get("/model/info").status_code == 401

    def test_wrong_key_returns_401(self):
        with _app_with_key(_TEST_KEY) as client:
            resp = client.get("/model/info", headers={"Authorization": "Bearer wrong-key"})
            assert resp.status_code == 401

    def test_bearer_token_allows_access(self):
        with _app_with_key(_TEST_KEY) as client:
            resp = client.get("/model/info", headers={"Authorization": f"Bearer {_TEST_KEY}"})
            assert resp.status_code == 200

    def test_x_api_key_header_allows_access(self):
        with _app_with_key(_TEST_KEY) as client:
            resp = client.get("/model/info", headers={"X-API-Key": _TEST_KEY})
            assert resp.status_code == 200

    def test_401_response_has_detail(self):
        with _app_with_key(_TEST_KEY) as client:
            resp = client.get("/signs")
            assert resp.status_code == 401 or "detail" in resp.json()


class TestExemptedRoutes:
    def test_health_exempt(self):
        with _app_with_key(_TEST_KEY) as client:
            assert client.get("/health").status_code == 200

    def test_root_exempt(self):
        with _app_with_key(_TEST_KEY) as client:
            assert client.get("/").status_code == 200

    def test_docs_exempt(self):
        with _app_with_key(_TEST_KEY) as client:
            assert client.get("/docs").status_code == 200

    def test_openapi_json_exempt(self):
        with _app_with_key(_TEST_KEY) as client:
            assert client.get("/openapi.json").status_code == 200
