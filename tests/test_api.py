import json

import pytest

from voices.api.schemas import MAX_CHARS
from voices.api.service import HashingEncoder, RouterService, resolve_model_dir
from voices.config import DEPARTMENTS, LANG_ORDER, MODELS


def test_health_reports_model_and_languages(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["languages"] == LANG_ORDER
    assert set(body["departments"]) == set(DEPARTMENTS.values())
    assert body["model_version"].startswith("v")


def test_predict_returns_valid_routing(client):
    r = client.post("/predict", json={"text": "Футбольный матч на Центральном стадионе перенесли на субботу."})
    assert r.status_code == 200
    body = r.json()
    assert body["department"] in DEPARTMENTS.values()
    assert 0.0 <= body["confidence"] <= 1.0
    probs = [t["probability"] for t in body["top3"]]
    assert probs == sorted(probs, reverse=True)
    assert body["top3"][0]["topic"] == body["topic"]
    assert body["detected_language"] in LANG_ORDER
    assert "112" in body["disclaimer"]


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_blank_text_is_rejected(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422


def test_too_long_text_is_rejected(client):
    assert client.post("/predict", json={"text": "а" * (MAX_CHARS + 1)}).status_code == 422


@pytest.mark.parametrize("payload", [{}, {"message": "hi"}, {"text": "hi", "user_id": 7}, {"text": 123}])
def test_malformed_payload_is_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_unknown_language_hint_is_rejected(client):
    assert client.post("/predict", json={"text": "hello", "language_hint": "de"}).status_code == 422


def test_language_hint_is_respected(client):
    r = client.post("/predict", json={"text": "Сәлеметсіз бе", "language_hint": "kk"})
    assert r.status_code == 200
    assert r.json()["detected_language"] == "kk"


@pytest.mark.parametrize(
    "text, lang",
    [
        ("Қалалық әкімдік жаңа саябақ салуды жоспарлап отыр.", "kk"),
        ("Городская администрация планирует построить новый парк.", "ru"),
        ("Shahar hokimligi yangi bog' qurishni rejalashtirmoqda.", "uz"),
        ("شەھەر ھۆكۈمىتى يېڭى باغچا قۇرۇشنى پىلانلاۋاتىدۇ.", "ug"),
    ],
)
def test_language_is_identified_from_the_text(client, text, lang):
    # the language identifier reads characters of the text, so it works with any encoder
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200
    assert r.json()["detected_language"] == lang


def test_low_confidence_goes_to_human_review():
    svc = RouterService(resolve_model_dir(MODELS), encoder=HashingEncoder())
    svc.threshold = 1.01  # no prediction can be this confident
    out = svc.predict("any message")
    assert out["needs_human_review"] is True
    assert "below threshold" in out["review_reason"]


def test_every_registered_version_loads_for_rollback():
    registry = json.loads((MODELS / "registry.json").read_text(encoding="utf-8"))
    assert registry["production"] in registry["versions"]
    for version in registry["versions"]:
        svc = RouterService(resolve_model_dir(MODELS, version), encoder=HashingEncoder())
        assert svc.version == version
        assert svc.predict("test message")["model_version"] == version


def test_prediction_log_never_stores_text(tmp_path, monkeypatch):
    log = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("VOICES_PREDICTION_LOG", str(log))
    svc = RouterService(resolve_model_dir(MODELS), encoder=HashingEncoder())
    secret = "my phone number is 8 701 000 00 00"
    svc.predict(secret)
    content = log.read_text(encoding="utf-8")
    assert secret not in content
    assert set(json.loads(content.splitlines()[0])) >= {"confidence", "topic", "language"}


def test_human_only_mode_sends_everything_to_review(monkeypatch):
    monkeypatch.setenv("VOICES_HUMAN_ONLY", "1")
    svc = RouterService(resolve_model_dir(MODELS), encoder=HashingEncoder())
    out = svc.predict("Футбольный матч перенесли на субботу.")
    assert out["needs_human_review"] is True
    assert "human-only" in out["review_reason"]
