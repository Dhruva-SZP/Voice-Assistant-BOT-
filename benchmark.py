"""Compare STT models on accuracy (WER) and latency.

By default the test audio is generated with TTS from the phrases below.
For a more honest result, add real recordings as samples/<name>.wav (or .mp3/.m4a/.webm)
with the exact spoken text in samples/<name>.txt.

Run:  python benchmark.py
"""
import asyncio
import csv
import re
import statistics
import time
from pathlib import Path

import jiwer

from main import synthesize, transcribe

MODELS = ["whisper-large-v3-turbo", "whisper-large-v3"]
RUNS = 3  # repeat each call; report the median latency
PHRASES = [
    "Please book a table for the whole family tomorrow evening.",
    "Can you recommend a lightweight open source model for real time transcription?",
    "My order has not arrived yet and I would like a refund.",
    "Interactive videos let viewers tap, swipe and choose what happens next.",
    "The weather is pleasant during the monsoon season.",
]


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def load_samples():
    samples = [(p[:24], p, asyncio.run(synthesize(p)), "tts.mp3") for p in PHRASES]
    for txt in sorted(Path("samples").glob("*.txt")):
        for ext in (".wav", ".mp3", ".m4a", ".webm"):
            audio = txt.with_suffix(ext)
            if audio.exists():
                samples.append((txt.stem, txt.read_text().strip(), audio.read_bytes(), audio.name))
                break
    return samples


def main():
    samples = load_samples()
    rows = []
    for model in MODELS:
        latencies, refs, hyps = [], [], []
        for _, ref, audio, filename in samples:
            runs = []
            for _ in range(RUNS):
                start = time.perf_counter()
                hyp = transcribe(audio, filename, model)
                runs.append((time.perf_counter() - start) * 1000)
            latencies.append(statistics.median(runs))
            refs.append(norm(ref))
            hyps.append(norm(hyp))
        rows.append({
            "model": model,
            "samples": len(samples),
            "wer_pct": round(100 * jiwer.wer(refs, hyps), 2),
            "median_latency_ms": round(statistics.median(latencies)),
        })

    with open("results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'model':<26}{'samples':>8}{'WER %':>9}{'median ms':>11}")
    for r in rows:
        print(f"{r['model']:<26}{r['samples']:>8}{r['wer_pct']:>9}{r['median_latency_ms']:>11}")


if __name__ == "__main__":
    main()
