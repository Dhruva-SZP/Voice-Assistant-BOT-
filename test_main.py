import base64

import groq
import httpx
from fastapi.testclient import TestClient

import main

client = TestClient(main.app, raise_server_exceptions=False)
AUDIO = {"audio": ("speech.webm", b"fake-audio", "audio/webm")}


def mock_pipeline(monkeypatch, transcript="hello there"):
    async def fake_tts(text):
        return b"fake-mp3"

    monkeypatch.setattr(main, "transcribe", lambda audio, filename, model=None: transcript)
    monkeypatch.setattr(main, "chat", lambda history, text, system: f"You said: {text}")
    monkeypatch.setattr(main, "synthesize", fake_tts)


def test_turn_returns_transcript_reply_audio_and_latency(monkeypatch):
    mock_pipeline(monkeypatch)
    r = client.post("/api/turn", files=AUDIO, data={"history": "[]"})
    body = r.json()
    assert r.status_code == 200
    assert body["transcript"] == "hello there"
    assert body["reply"] == "You said: hello there"
    assert base64.b64decode(body["audio_b64"]) == b"fake-mp3"
    assert set(body["latency_ms"]) == {"stt", "llm", "tts", "total"}


def test_empty_upload_is_rejected(monkeypatch):
    mock_pipeline(monkeypatch)
    r = client.post("/api/turn", files={"audio": ("a.webm", b"", "audio/webm")})
    assert r.status_code == 400


def test_silence_returns_422(monkeypatch):
    mock_pipeline(monkeypatch, transcript="")
    r = client.post("/api/turn", files=AUDIO)
    assert r.status_code == 422


def test_invalid_history_returns_400(monkeypatch):
    mock_pipeline(monkeypatch)
    r = client.post("/api/turn", files=AUDIO, data={"history": "not json"})
    assert r.status_code == 400


def test_non_list_history_returns_400(monkeypatch):
    mock_pipeline(monkeypatch)
    r = client.post("/api/turn", files=AUDIO, data={"history": '{"role": "user"}'})
    assert r.status_code == 400
    assert "list" in r.json()["detail"]


def test_missing_api_key_returns_401_json(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", main.PLACEHOLDER_API_KEY)
    r = client.post("/api/turn", files=AUDIO)
    assert r.status_code == 401
    assert r.headers["content-type"].startswith("application/json")
    assert "GROQ_API_KEY" in r.json()["detail"]


def test_groq_auth_error_returns_401_json(monkeypatch):
    def bad_transcribe(*_args, **_kwargs):
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/audio/transcriptions")
        resp = httpx.Response(401, request=req)
        raise groq.AuthenticationError(
            "Invalid API Key", response=resp, body={"error": {"message": "Invalid API Key"}}
        )

    monkeypatch.setattr(main, "transcribe", bad_transcribe)
    r = client.post("/api/turn", files=AUDIO)
    assert r.status_code == 401
    assert r.headers["content-type"].startswith("application/json")
    assert "Invalid Groq API key" in r.json()["detail"]


def test_unhandled_error_still_returns_json(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("unexpected failure")

    monkeypatch.setattr(main, "transcribe", boom)
    r = client.post("/api/turn", files=AUDIO)
    assert r.status_code == 500
    assert r.headers["content-type"].startswith("application/json")
    assert "unexpected failure" in r.json()["detail"]


def test_text_turn_and_config_status(monkeypatch, tmp_path):
    mock_pipeline(monkeypatch)
    env_file = tmp_path / ".env"
    monkeypatch.setattr(main, "ENV_PATH", env_file)
    monkeypatch.setattr(main, "_last_dotenv", {})
    monkeypatch.setenv("GROQ_API_KEY", main.PLACEHOLDER_API_KEY)

    status_before = client.get("/api/status")
    assert status_before.status_code == 200
    assert status_before.json()["api_key_configured"] is False

    cfg = client.post(
        "/api/config",
        json={"api_key": "gsk_test_123", "llm_model": "openai/gpt-oss-20b"},
    )
    assert cfg.status_code == 200
    assert cfg.json()["api_key_configured"] is True
    assert cfg.json()["llm_model"] == "openai/gpt-oss-20b"
    assert "gsk_test_123" not in str(cfg.json())

    r = client.post("/api/text", json={"text": "hello world", "history": []})
    assert r.status_code == 200
    assert r.json()["transcript"] == "hello world"
    assert r.json()["reply"] == "You said: hello world"
    assert r.json()["latency_ms"]["stt"] == 0


def test_vercel_readonly_config_is_blocked(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    status = client.get("/api/status")
    assert status.status_code == 200
    assert status.json()["config_writable"] is False

    res = client.post("/api/config", json={"api_key": "gsk_should_block"})
    assert res.status_code == 403
    assert "read-only" in res.json()["detail"].lower()


def test_per_request_api_key_header_overrides_missing_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", main.PLACEHOLDER_API_KEY)
    seen = {}

    class FakeGroq:
        def __init__(self, api_key):
            seen["api_key"] = api_key

        class chat:
            class completions:
                @staticmethod
                def create(**_kwargs):
                    class Msg:
                        content = "Hi from header key"

                    class Choice:
                        message = Msg()

                    class Resp:
                        choices = [Choice()]

                    return Resp()

    async def fake_tts(_text):
        return b"fake-mp3"

    monkeypatch.setattr(main, "Groq", FakeGroq)
    monkeypatch.setattr(main, "synthesize", fake_tts)

    r = client.post(
        "/api/text",
        json={"text": "hello"},
        headers={"X-Groq-Api-Key": "gsk_header_key_456"},
    )
    assert r.status_code == 200
    assert seen["api_key"] == "gsk_header_key_456"
    assert r.json()["reply"] == "Hi from header key"
