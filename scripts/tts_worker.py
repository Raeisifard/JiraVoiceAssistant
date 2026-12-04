import os
import sys
import json
import uuid
import traceback
from pathlib import Path
from contextlib import redirect_stdout

# --------------------------------------------------
# Paths and CPU-only configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
TTS_ROOT = BASE_DIR / "third_party" / "persian_tts"
TTS_SCRIPTS = TTS_ROOT / "scripts"
VOICE_FILE = TTS_ROOT / "voices" / "female_narration.wav"
OUTPUT_DIR = BASE_DIR / "data" / "tts" / "responses"

os.environ["PARSIGO_EP"] = "cpu"

sys.path.insert(0, str(TTS_SCRIPTS))

# --------------------------------------------------
# JSON protocol
# stdout is reserved exclusively for JSON responses.
# Engine diagnostic output goes to stderr.
# --------------------------------------------------

def send(data):
    sys.stdout.write(json.dumps(data, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def initialize():
    if not VOICE_FILE.is_file():
        raise FileNotFoundError(f"Voice file not found: {VOICE_FILE}")

    engine_module = __import__("tts_onnx")
    OnnxTts = engine_module.OnnxTts

    with redirect_stdout(sys.stderr):
        engine = OnnxTts()

    return engine


def process_request(engine, request):
    text = request.get("text")

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Request field 'text' must be a non-empty string")

    pace = request.get("pace", 1.0)

    if isinstance(pace, bool) or not isinstance(pace, (int, float)) or pace <= 0:
        raise ValueError("'pace' must be a positive number")

    mode = request.get("mode", "split")

    if mode not in ("split", "pack"):
        raise ValueError("'mode' must be 'split' or 'pack'")

    seed = request.get("seed")

    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("'seed' must be an integer or null")

    print("TTS_DEBUG_TYPE:", type(text).__name__, file=sys.stderr)
    print("TTS_DEBUG_LENGTH:", len(text), file=sys.stderr)
    print("TTS_DEBUG_REPR:", repr(text), file=sys.stderr)
    print("TTS_DEBUG_PERSIAN_CHARS:", [
        hex(ord(ch)) for ch in text
        if "\\u0600" <= ch <= "\\u06FF"
    ], file=sys.stderr)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"speech_{uuid.uuid4().hex}.wav"

    import soundfile as sf

    with redirect_stdout(sys.stderr):
        audio = engine.synthesize_text(
            text=text,
            voice_wav=str(VOICE_FILE),
            seed=seed,
            pace=float(pace),
            mode=mode,
        )

    sf.write(str(output_path), audio, engine.sample_rate)

    duration = len(audio) / engine.sample_rate

    return {
        "ok": True,
        "output_path": str(output_path),
        "sample_rate": engine.sample_rate,
        "duration_seconds": round(duration, 3),
        "voice": VOICE_FILE.name,
    }


def main():
    try:
        engine = initialize()

        send({
            "event": "ready",
            "ok": True,
            "sample_rate": engine.sample_rate,
            "voice": VOICE_FILE.name,
            "device": "CPU",
        })

    except Exception as exc:
        send({
            "event": "startup_error",
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })
        return 1

    for line in sys.stdin:
        line = line.strip()

        if not line:
            continue

        try:
            request = json.loads(line)

            if request.get("command") == "quit":
                send({"ok": True, "event": "shutdown"})
                break

            result = process_request(engine, request)
            send(result)

        except Exception as exc:
            send({
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })

    return 0


if __name__ == "__main__":
    sys.exit(main())