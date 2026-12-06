# Voice Agent Lab

A small voice-agent prototype for exploring the speech-to-text, LLM and text-to-speech loop, and for measuring where the latency goes.

Tap the button, speak, and the agent talks back. Every reply shows a latency bar split into STT, LLM and TTS time.

## Pipeline

```
mic (browser) -> FastAPI /api/turn -> Groq Whisper (STT) -> Groq Llama (LLM) -> edge-tts (TTS) -> audio reply
                                          |                      |                    |
                                          +---- per-stage latency in ms, returned with every turn
```

| Stage | Default | Swap via `.env` |
|-------|---------|-----------------|
| STT | `whisper-large-v3-turbo` (Groq) | `STT_MODEL` |
| LLM | `qwen/qwen3.8-27b` (Groq) | `LLM_MODEL` |
| TTS | `edge-tts` (`en-US-AriaNeural`) | `TTS_VOICE` |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your GROQ_API_KEY
uvicorn main:app --reload   # open http://127.0.0.1:8000
```

Use Chrome or Edge on `localhost`; browsers only allow microphone access on `localhost` or HTTPS.

## Benchmark STT models

```bash
python benchmark.py
```

Compares Whisper models on word error rate (WER) and median latency, and writes `results.csv`. By default the audio is TTS-generated, which is clean and easy. For realistic numbers, add your own recordings as `samples/<name>.wav` with the exact spoken text in `samples/<name>.txt`.

### Results

Fill this in after running the benchmark on your machine.

| Model | Samples | WER % | Median latency (ms) |
|-------|---------|-------|---------------------|
|       |         |       |                     |

## Tests

```bash
pytest
```

The tests mock the three providers, so they run without an API key.

## Design notes

- **Short replies by design.** The system prompt asks for one to three spoken-style sentences. Long answers are slow to synthesize and tiring to listen to.
- **Bounded context.** Only the last 10 messages go to the LLM to keep latency flat in long conversations.
- **Silence handling.** Whisper can return empty text or hallucinate on silence, so empty transcripts return a clear 422 instead of being sent to the LLM.

## Ideas to extend

- Stream LLM tokens and start TTS per sentence to cut time-to-first-audio.
- Replace tap-to-talk with voice activity detection and barge-in (interrupting the agent).
- Add a local STT option (`faster-whisper`) and compare cost, latency and WER against the hosted models.
- Swap `edge-tts` for another TTS provider and compare voices and latency in the benchmark.
