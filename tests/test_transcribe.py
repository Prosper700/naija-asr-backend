"""Tests for /transcribe endpoint."""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_transcribe_missing_file():
    response = client.post("/api/v1/transcribe")
    assert response.status_code == 422


@pytest.mark.skip(reason="Requires loaded models and real audio file")
def test_transcribe_hausa_audio():
    with open("tests/test_audio/sample.wav", "rb") as f:
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("sample.wav", f, "audio/wav")},
            data={"language": "hausa"},
        )
    assert response.status_code == 200
    body = response.json()
    assert "transcription" in body
    assert len(body["transcription"]) > 0
