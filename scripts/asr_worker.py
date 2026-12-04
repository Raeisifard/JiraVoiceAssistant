import sys
import json
import traceback
from pathlib import Path
from time import perf_counter
from math import gcd

import numpy as np
import soundfile as sf
import sherpa_onnx
from scipy.signal import resample_poly

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "asr" / "nemotron-farsi"

def send(data):
    print(json.dumps(data, ensure_ascii=True), flush=True)

def initialize():
    required = [
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "joiner.int8.onnx",
        "tokens.txt",
    ]

    for name in required:
        path = MODEL_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"Model file missing: {path}")

    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(MODEL_DIR / "tokens.txt"),
        encoder=str(MODEL_DIR / "encoder.int8.onnx"),
        decoder=str(MODEL_DIR / "decoder.int8.onnx"),
        joiner=str(MODEL_DIR / "joiner.int8.onnx"),
        num_threads=4,
        sample_rate=16000,
        feature_dim=128,
        provider="cpu",
    )

def transcribe(recognizer, audio_path):
    path = Path(audio_path).resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    audio, sample_rate = sf.read(str(path), dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if len(audio) == 0:
        raise ValueError("Audio file is empty")

    if sample_rate != 16000:
        factor = gcd(sample_rate, 16000)
        audio = resample_poly(
            audio,
            16000 // factor,
            sample_rate // factor
        ).astype(np.float32)

    stream = recognizer.create_stream()
    stream.set_option("language", "fa-IR")
    stream.accept_waveform(16000, audio)
    stream.input_finished()

    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)

    return recognizer.get_result(stream)

def main():
    start = perf_counter()

    try:
        recognizer = initialize()
        send({
            "event": "ready",
            "ok": True,
            "device": "CPU",
            "language": "fa-IR",
            "initialization_seconds": round(perf_counter() - start, 3)
        })
    except Exception as exc:
        send({
            "event": "startup_error",
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc()
        })
        return 1

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)

            if request.get("command") == "quit":
                send({"event": "shutdown", "ok": True})
                break

            audio_path = request.get("audio_path")
            if not isinstance(audio_path, str) or not audio_path.strip():
                raise ValueError("audio_path is required")

            request_start = perf_counter()
            result = transcribe(recognizer, audio_path)

            send({
                "ok": True,
                "text": result,
                "processing_seconds": round(
                    perf_counter() - request_start, 3
                )
            })

        except Exception as exc:
            send({
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc()
            })

    return 0

if __name__ == "__main__":
    sys.exit(main())
