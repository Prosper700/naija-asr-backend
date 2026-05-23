"""
Tests for /api/translate endpoint.

Run with:
    pytest tests/test_translate.py
"""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_translate_hausa_to_english():
    """Translate Hausa text to English."""
    response = client.post(
        "/api/translate",
        json={
            "text": "Na san shugaban dalibai maza na makarantar",
            "source_language": "hausa",
            "target_language": "english",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "translation" in data
    assert len(data["translation"]) > 0
    assert data["source_language"] == "hausa"
    assert data["target_language"] == "english"


def test_translate_same_language():
    """Same source and target should return original text."""
    text = "Hello world"
    response = client.post(
        "/api/translate",
        json={
            "text": text,
            "source_language": "english",
            "target_language": "english",
        },
    )
    assert response.status_code == 200
    assert response.json()["translation"] == text


def test_translate_empty_text():
    """Empty text should return 422."""
    response = client.post(
        "/api/translate",
        json={
            "text": "",
            "source_language": "hausa",
            "target_language": "english",
        },
    )
    assert response.status_code == 422


def test_translate_invalid_language():
    """Unsupported language should return 422."""
    response = client.post(
        "/api/translate",
        json={
            "text": "hello",
            "source_language": "klingon",
            "target_language": "english",
        },
    )
    assert response.status_code == 422
