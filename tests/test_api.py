from fastapi.testclient import TestClient

from src.api.main import app
from src.models.aspects import tag_aspects


def test_health():
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_analyze_sentiment_and_aspects():
    with TestClient(app) as client:
        neg = client.post("/analyze", json={"text": "constant crashes and I want a refund"}).json()
        pos = client.post(
            "/analyze",
            json={"text": "Amazing story and gorgeous graphics, one of the best games ever"},
        ).json()
    assert neg["sentiment"] == "negative"
    assert pos["sentiment"] == "positive"
    assert "story" in pos["aspects"]


def test_analyze_rejects_empty_text():
    with TestClient(app) as client:
        assert client.post("/analyze", json={"text": ""}).status_code == 422


def test_tag_aspects():
    assert "bugs" in tag_aspects("so many crashes")
    assert tag_aspects("🔲 Easy ✅ Normal 🔲 Hard") == []  # checklist reviews are skipped