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


def _signs(client):
    resp = client.get("/signs").json()
    return resp.get("signs", resp) if isinstance(resp, dict) else resp


class TestSignsList:
    def test_signs_endpoint_returns_200(self, client):
        assert client.get("/signs").status_code == 200

    def test_signs_returns_list(self, client):
        data = client.get("/signs").json()
        assert "signs" in data or isinstance(data, list)

    def test_signs_has_expected_count(self, client):
        assert len(_signs(client)) >= 51

    def test_signs_items_have_required_fields(self, client):
        for item in _signs(client)[:5]:
            assert "label" in item
            assert "emoji" in item
            assert "category" in item

    def test_signs_includes_alphabet(self, client):
        labels = {s["label"] for s in _signs(client)}
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            assert ch in labels

    def test_signs_includes_numbers(self, client):
        labels = {s["label"] for s in _signs(client)}
        for d in "0123456789":
            assert d in labels

    def test_signs_includes_common_words(self, client):
        labels = {s["label"] for s in _signs(client)}
        for word in {"Hello", "ThankYou", "Please", "Yes", "No", "ILoveYou"}:
            assert word in labels


class TestSignDetail:
    def test_known_sign_returns_200(self, client):
        assert client.get("/signs/A").status_code == 200

    def test_known_sign_has_fields(self, client):
        data = client.get("/signs/A").json()
        assert all(k in data for k in ("label", "emoji", "description", "category"))

    def test_sign_label_matches_request(self, client):
        assert client.get("/signs/Hello").json()["label"] == "Hello"

    def test_number_sign_detail(self, client):
        data = client.get("/signs/5").json()
        assert data["label"] == "5"
        assert data["emoji"]

    def test_word_sign_has_description(self, client):
        assert len(client.get("/signs/ThankYou").json().get("description", "")) > 5

    def test_alphabet_sign_category(self, client):
        assert client.get("/signs/Z").json()["category"].lower() in ("alphabet", "letter", "letters")

    @pytest.mark.parametrize("label", ["XYZ", "INVALID", "foo bar", "123abc"])
    def test_unknown_sign_returns_404(self, client, label):
        assert client.get(f"/signs/{label}").status_code == 404

    def test_sign_emoji_is_nonempty(self, client):
        for label in ["A", "1", "Hello", "ILoveYou"]:
            assert client.get(f"/signs/{label}").json().get("emoji")
