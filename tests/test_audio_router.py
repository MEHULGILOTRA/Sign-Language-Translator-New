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


class TestAudioExport:
    def test_audio_export_returns_200_or_503(self, client):
        resp = client.post("/export/audio", json={"text": "hello world"})
        assert resp.status_code in (200, 503)

    def test_audio_export_empty_text_422(self, client):
        assert client.post("/export/audio", json={"text": ""}).status_code == 422

    def test_audio_export_missing_text_422(self, client):
        assert client.post("/export/audio", json={}).status_code == 422

    def test_audio_export_content_type_on_success(self, client):
        resp = client.post("/export/audio", json={"text": "hello"})
        if resp.status_code == 200:
            ct = resp.headers.get("content-type", "")
            assert "audio" in ct or "octet-stream" in ct

    def test_audio_export_long_text(self, client):
        text = "Hello please help me eat and drink " * 5
        assert client.post("/export/audio", json={"text": text.strip()}).status_code in (200, 503)


class TestSpellExport:
    def test_spell_returns_200(self, client):
        resp = client.post("/export/spell", json={"letters": ["H", "E", "L", "L", "O"], "n_suggestions": 3})
        assert resp.status_code == 200

    def test_spell_response_has_suggestions_key(self, client):
        data = client.post("/export/spell", json={"letters": ["H", "E", "L", "P"]}).json()
        assert "suggestions" in data

    def test_spell_suggestions_is_list(self, client):
        data = client.post("/export/spell", json={"letters": ["G", "O", "O", "D"]}).json()
        assert isinstance(data["suggestions"], list)

    def test_spell_suggestion_has_word_and_score(self, client):
        suggestions = client.post("/export/spell", json={"letters": ["T", "H", "E"]}).json()["suggestions"]
        if suggestions:
            assert "word" in suggestions[0]
            assert "score" in suggestions[0]

    def test_spell_empty_letters_returns_empty(self, client):
        assert client.post("/export/spell", json={"letters": []}).json()["suggestions"] == []

    def test_spell_respects_n_suggestions_limit(self, client):
        data = client.post("/export/spell", json={"letters": ["A", "N"], "n_suggestions": 2}).json()
        assert len(data["suggestions"]) <= 2

    def test_spell_nonsense_letters_returns_list(self, client):
        data = client.post("/export/spell", json={"letters": ["X", "Q", "Z", "J", "V"]}).json()
        assert isinstance(data["suggestions"], list)


class TestNgramExport:
    def test_ngram_returns_200(self, client):
        assert client.post("/export/ngram", json={"letters": ["H", "E", "L", "L", "O"]}).status_code == 200

    def test_ngram_response_structure(self, client):
        data = client.post("/export/ngram", json={"letters": ["G", "O", "O", "D"]}).json()
        assert "suggestions" in data
        assert isinstance(data["suggestions"], list)

    def test_ngram_suggestions_have_scores(self, client):
        for s in client.post("/export/ngram", json={"letters": ["T", "H", "A", "N", "K"]}).json()["suggestions"]:
            assert "word" in s
            assert "combined_score" in s

    def test_ngram_combined_score_in_range(self, client):
        for s in client.post("/export/ngram", json={"letters": ["H", "E", "L", "P"]}).json()["suggestions"]:
            assert 0.0 <= s["combined_score"] <= 1.0

    def test_ngram_sorted_by_score(self, client):
        scores = [s["combined_score"] for s in client.post("/export/ngram", json={"letters": ["W", "O", "R", "K"]}).json()["suggestions"]]
        assert scores == sorted(scores, reverse=True)

    def test_ngram_empty_letters(self, client):
        assert client.post("/export/ngram", json={"letters": []}).json()["suggestions"] == []
