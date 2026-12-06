"""Voice Agent Lab: speech in -> STT -> LLM -> TTS -> speech out, with per-stage latency."""
import base64
import contextvars
import json
import os
import re
import time
from pathlib import Path

import edge_tts
import groq
from dotenv import dotenv_values, load_dotenv, set_key
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from groq import Groq
from pydantic import BaseModel

BASE_DIR = Path(__file__).parent
ENV_PATH = BASE_DIR / ".env"
PLACEHOLDER_API_KEY = "your_groq_api_key_here"

load_dotenv(ENV_PATH)

STT_MODEL = os.getenv("STT_MODEL", "whisper-large-v3-turbo")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")
TTS_VOICE = os.getenv("TTS_VOICE", "en-US-AriaNeural")
SYSTEM_PROMPT = (
    "You are a voice assistant. Answer in one to three short, natural spoken "
    "sentences. Never use markdown, lists, or emojis."
)

app = FastAPI(title="Voice Agent Lab")
_client = None
_client_key = None
_last_dotenv: dict[str, str | None] = (
    dict(dotenv_values(ENV_PATH)) if ENV_PATH.exists() else {}
)
_req_llm_model: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_req_llm_model", default=None
)
_req_tts_voice: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_req_tts_voice", default=None
)
_req_api_key: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_req_api_key", default=None
)


def _config_writable() -> bool:
    if os.getenv("VERCEL"):
        return False
    return os.getenv("ALLOW_UI_CONFIG", "true").strip().lower() != "false"


def _sync_dotenv() -> None:
    """Reload changed values from .env without overriding explicit process env vars."""
    global _last_dotenv
    if not ENV_PATH.exists():
        return
    current = dict(dotenv_values(ENV_PATH))
    if current != _last_dotenv:
        for key, value in current.items():
            if value is not None and _last_dotenv.get(key) != value:
                os.environ[key] = value
        _last_dotenv = current


def _setting(name: str, default: str) -> str:
    if name == "LLM_MODEL" and _req_llm_model.get():
        return str(_req_llm_model.get()).strip()
    if name == "TTS_VOICE" and _req_tts_voice.get():
        return str(_req_tts_voice.get()).strip()
    _sync_dotenv()
    return (os.getenv(name) or default).strip()


def _is_valid_api_key(key: str) -> bool:
    return bool(key and key != PLACEHOLDER_API_KEY)


def _extract_groq_detail(exc: groq.APIStatusError) -> str:
    if isinstance(exc.body, dict):
        err = exc.body.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if exc.body.get("message"):
            return str(exc.body["message"])
    return str(exc)


def _map_groq_error(exc: Exception, stage: str) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, groq.AuthenticationError):
        return HTTPException(
            401,
            "Invalid Groq API key. Update your GROQ_API_KEY in Settings or .env and try again.",
        )
    if isinstance(exc, groq.RateLimitError):
        return HTTPException(
            429,
            f"Groq rate limit reached during {stage}. Wait a moment and try again.",
        )
    if isinstance(exc, groq.APITimeoutError):
        return HTTPException(
            504,
            f"Groq timed out during {stage}. Please try again.",
        )
    if isinstance(exc, groq.APIConnectionError):
        return HTTPException(
            502,
            f"Could not connect to Groq during {stage}. Check your internet connection.",
        )
    if isinstance(exc, groq.APIStatusError):
        status = exc.status_code if 400 <= exc.status_code < 500 else 502
        return HTTPException(status, f"{stage} failed: {_extract_groq_detail(exc)}")
    if isinstance(exc, groq.GroqError):
        return HTTPException(502, f"{stage} failed: {exc}")
    return HTTPException(500, f"{stage} failed: {exc}")


def _parse_history(history: str) -> list[dict]:
    try:
        past = json.loads(history)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "history must be a JSON list of messages.") from exc
    if not isinstance(past, list):
        raise HTTPException(400, "history must be a JSON list of messages.")
    return past


def _status_payload() -> dict:
    _sync_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    return {
        "api_key_configured": _is_valid_api_key(api_key),
        "config_writable": _config_writable(),
        "stt_model": _setting("STT_MODEL", STT_MODEL),
        "llm_model": _setting("LLM_MODEL", LLM_MODEL),
        "tts_voice": _setting("TTS_VOICE", TTS_VOICE),
        "default_system_prompt": SYSTEM_PROMPT,
    }


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Guarantee JSON error responses instead of Starlette plain-text 500 errors."""
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {exc}"},
    )


def client() -> Groq:
    global _client, _client_key
    req_key = (_req_api_key.get() or "").strip()
    if _is_valid_api_key(req_key):
        return Groq(api_key=req_key)
    _sync_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not _is_valid_api_key(api_key):
        raise HTTPException(
            401,
            "Groq API key is not configured. Add your GROQ_API_KEY in Settings or .env.",
        )
    if _client is None or _client_key != api_key:
        _client = Groq(api_key=api_key)
        _client_key = api_key
    return _client


def transcribe(audio: bytes, filename: str, model: str | None = None) -> str:
    result = client().audio.transcriptions.create(
        file=(filename, audio),
        model=model or _setting("STT_MODEL", STT_MODEL),
        response_format="json",
        temperature=0.0,
    )
    return result.text.strip()


def chat(history: list[dict], user_text: str, system_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        *history[-10:],  # keep the context window (and latency) small
        {"role": "user", "content": user_text},
    ]
    model = _setting("LLM_MODEL", LLM_MODEL)
    extra = {"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}
    result = client().chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=500,
        temperature=0.6,
        **extra,
    )
    content = result.choices[0].message.content or ""
    return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()


async def synthesize(text: str) -> bytes:
    audio = bytearray()
    voice = _setting("TTS_VOICE", TTS_VOICE)
    async for chunk in edge_tts.Communicate(text, voice).stream():
        if chunk["type"] == "audio":
            audio += chunk["data"]
    return bytes(audio)


async def _complete_turn(
    past: list[dict],
    user_text: str,
    system_prompt: str,
    stt_ms: int,
    t_llm_start: float,
    llm_model: str = "",
    tts_voice: str = "",
) -> dict:
    prompt = system_prompt.strip() or SYSTEM_PROMPT
    llm_tok = _req_llm_model.set(llm_model.strip() or None)
    tts_tok = _req_tts_voice.set(tts_voice.strip() or None)
    try:
        try:
            reply = await run_in_threadpool(chat, past, user_text, prompt)
        except Exception as exc:
            raise _map_groq_error(exc, "LLM") from exc
        if not reply:
            raise HTTPException(502, "LLM returned an empty response.")
        t_tts_start = time.perf_counter()

        try:
            speech = await synthesize(reply)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(502, f"Speech synthesis (TTS) failed: {exc}") from exc
        if not speech:
            raise HTTPException(502, "Speech synthesis returned empty audio.")
        t_end = time.perf_counter()
    finally:
        _req_llm_model.reset(llm_tok)
        _req_tts_voice.reset(tts_tok)

    llm_ms = round((t_tts_start - t_llm_start) * 1000)
    tts_ms = round((t_end - t_tts_start) * 1000)
    return {
        "transcript": user_text,
        "reply": reply,
        "audio_b64": base64.b64encode(speech).decode(),
        "latency_ms": {
            "stt": stt_ms,
            "llm": llm_ms,
            "tts": tts_ms,
            "total": stt_ms + llm_ms + tts_ms,
        },
    }


class ConfigUpdate(BaseModel):
    api_key: str | None = None
    stt_model: str | None = None
    llm_model: str | None = None
    tts_voice: str | None = None


class TextTurnRequest(BaseModel):
    text: str
    history: list[dict] = []
    system_prompt: str = ""
    llm_model: str = ""
    tts_voice: str = ""


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/status")
def status():
    return _status_payload()


@app.post("/api/config")
def update_config(payload: ConfigUpdate):
    global _client, _client_key, _last_dotenv
    if not _config_writable():
        raise HTTPException(
            403,
            "Server configuration is read-only in hosted mode. Set GROQ_API_KEY in Vercel Environment Variables.",
        )
    updates: dict[str, str] = {}
    if payload.api_key is not None:
        key = payload.api_key.strip()
        if not key or key == PLACEHOLDER_API_KEY:
            raise HTTPException(400, "Please enter a valid Groq API key.")
        updates["GROQ_API_KEY"] = key
    if payload.stt_model is not None and payload.stt_model.strip():
        updates["STT_MODEL"] = payload.stt_model.strip()
    if payload.llm_model is not None and payload.llm_model.strip():
        updates["LLM_MODEL"] = payload.llm_model.strip()
    if payload.tts_voice is not None and payload.tts_voice.strip():
        updates["TTS_VOICE"] = payload.tts_voice.strip()

    if updates:
        if not ENV_PATH.exists():
            ENV_PATH.touch()
        for env_key, env_val in updates.items():
            set_key(str(ENV_PATH), env_key, env_val, quote_mode="auto")
            os.environ[env_key] = env_val
        _last_dotenv = dict(dotenv_values(ENV_PATH))
        if "GROQ_API_KEY" in updates:
            _client = None
            _client_key = None

    return _status_payload()


@app.post("/api/turn")
async def turn(
    audio: UploadFile = File(...),
    history: str = Form("[]"),
    system_prompt: str = Form(""),
    stt_model: str = Form(""),
    llm_model: str = Form(""),
    tts_voice: str = Form(""),
    x_groq_api_key: str = Header(default=""),
):
    data = await audio.read()
    if not data:
        raise HTTPException(400, "The audio upload was empty.")
    past = _parse_history(history)

    key_tok = _req_api_key.set(x_groq_api_key.strip() or None)
    try:
        t0 = time.perf_counter()
        try:
            text = await run_in_threadpool(
                transcribe,
                data,
                audio.filename or "speech.webm",
                stt_model.strip() or None,
            )
        except Exception as exc:
            raise _map_groq_error(exc, "Speech-to-text (STT)") from exc
        t1 = time.perf_counter()
        if not text:  # Whisper can return nothing (or hallucinate) on silence
            raise HTTPException(422, "No speech detected. Try again, closer to the mic.")

        stt_ms = round((t1 - t0) * 1000)
        return await _complete_turn(
            past, text, system_prompt, stt_ms, t1, llm_model, tts_voice
        )
    finally:
        _req_api_key.reset(key_tok)


@app.post("/api/text")
async def text_turn(
    payload: TextTurnRequest,
    x_groq_api_key: str = Header(default=""),
):
    user_text = payload.text.strip()
    if not user_text:
        raise HTTPException(400, "Message text cannot be empty.")
    key_tok = _req_api_key.set(x_groq_api_key.strip() or None)
    try:
        return await _complete_turn(
            payload.history,
            user_text,
            payload.system_prompt,
            0,
            time.perf_counter(),
            payload.llm_model,
            payload.tts_voice,
        )
    finally:
        _req_api_key.reset(key_tok)
