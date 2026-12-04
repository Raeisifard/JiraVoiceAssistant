import sys
import json
import subprocess
import threading
import traceback
from pathlib import Path
from datetime import datetime

import numpy as np
import sounddevice as sd
import soundfile as sf

BASE = Path(__file__).resolve().parent.parent
SCRIPTS = BASE / "scripts"
AUDIO_DIR = BASE / "data" / "audio" / "conversations"
OUTPUT_DEVICE = 13
INPUT_DEVICE = 15
SAMPLE_RATE = 48000
CHANNELS = 1

ASR_PYTHON = BASE / ".venv" / "Scripts" / "python.exe"
TTS_PYTHON = BASE / ".venv-tts" / "Scripts" / "python.exe"
PYTHON = ASR_PYTHON

workers = {}

def log(message):
    print(f"\n{message}", flush=True)

def start_worker(name, executable, script):
    process = subprocess.Popen(
        [str(executable), str(SCRIPTS / script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1
    )

    workers[name] = process

    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"{name} worker exited without a startup response")

    result = json.loads(line)

    if not result.get("ok"):
        raise RuntimeError(f"{name} startup failed: {result}")

    log(f"{name} ready: {result}")
    return process

def worker_request(name, payload):
    process = workers[name]

    if process.poll() is not None:
        raise RuntimeError(f"{name} worker is not running")

    process.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
    process.stdin.flush()

    line = process.stdout.readline()

    if not line:
        raise RuntimeError(f"{name} worker returned no response")

    result = json.loads(line)

    if not result.get("ok"):
        raise RuntimeError(f"{name} request failed: {result}")

    return result

from pathlib import Path
import soundfile as sf
import sounddevice as sd
import numpy as np
from datetime import datetime

def record_audio():
    input("Press Enter to start recording...")

    duration = 10

    log(f"Recording for {duration} seconds. Speak Persian now...")

    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        device=INPUT_DEVICE
    )

    sd.wait()

    audio = np.asarray(audio[:, 0], dtype=np.float32)

    if len(audio) < SAMPLE_RATE // 2:
        raise ValueError("Recording is too short")

    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio ** 2)))

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    filename = datetime.now().strftime("user_%Y%m%d_%H%M%S_%f.wav")
    path = AUDIO_DIR / filename

    sf.write(str(path), audio, SAMPLE_RATE)

    log(f"Audio saved: {path.name}")
    log(f"Duration: {len(audio) / SAMPLE_RATE:.2f}s | Peak: {peak:.5f} | RMS: {rms:.5f}")

    return path

def play_response(audio_path):
    from scipy.signal import resample_poly
    from math import gcd

    audio, sample_rate = sf.read(str(audio_path), dtype="float32")

    target_sample_rate = 48000
    if sample_rate != target_sample_rate:
        divisor = gcd(target_sample_rate, sample_rate)
        audio = resample_poly(
            audio,
            target_sample_rate // divisor,
            sample_rate // divisor,
            axis=0
        )
        sample_rate = target_sample_rate

    if audio.ndim == 1:
        audio = audio.reshape(-1, 1)

    log(f"Playing audio at {sample_rate} Hz")

    sd.play(
        audio,
        samplerate=sample_rate,
        device=OUTPUT_DEVICE
    )
    sd.wait()

def shutdown():
    for name, process in workers.items():
        try:
            if process.poll() is None:
                process.stdin.write('{"command":"quit"}\n')
                process.stdin.flush()
                process.wait(timeout=10)
                log(f"{name} stopped")
        except Exception:
            process.kill()

def main():
    log("Starting offline voice assistant...")

    try:
        start_worker("ASR", ASR_PYTHON, "asr_worker.py")
        start_worker("Gemma", PYTHON, "gemma_worker.py")
        start_worker("TTS", TTS_PYTHON, "tts_worker.py")

        log("All workers are ready.")
        log("Push-to-Talk mode. Press Ctrl+C to exit.")

        while True:
            audio_path = record_audio()

            log("Recognizing Persian speech...")
            asr = worker_request("ASR", {
                "audio_path": str(audio_path)
            })

            raw_text = asr["text"].strip()

            if not raw_text:
                log("No speech recognized. Please try again.")
                continue

            log(f"ASR raw transcript: {raw_text}")

            if raw_text in ("خروج", "خداحافظ", "پایان مکالمه"):
                log("Exit command received.")
                break

            log("Sending transcript to Gemma...")
            log(f"DEBUG input length: {len(raw_text)}")
            log(f"DEBUG input repr: {raw_text!r}")
            log(f"DEBUG input codepoints: {[hex(ord(ch)) for ch in raw_text]}")
            response = worker_request("Gemma", {
                "text": raw_text
            })

            answer = response["text"].strip()
            log(f"Assistant: {answer}")
            log(f"DEBUG answer type: {type(answer).__name__}")
            log(f"DEBUG answer length: {len(answer)}")
            log(f"DEBUG answer repr: {answer!r}")
            log(f"DEBUG answer codepoints: {[hex(ord(ch)) for ch in answer]}")
            log(f"Gemma response time: {response['elapsed_seconds']}s")

            log("Synthesizing speech with Pocket-TTS...")
            speech = worker_request("TTS", {
                "text": answer,
                "pace": 1.0,
                "mode": "split"
            })

            log(f"Playing response ({speech['duration_seconds']}s)...")
            play_response(speech["output_path"])

    except KeyboardInterrupt:
        log("Interrupted by user.")

    except Exception as exc:
        log(f"ERROR: {exc}")
        traceback.print_exc()

    finally:
        log("Shutting down workers...")
        shutdown()
        log("Assistant stopped.")

if __name__ == "__main__":
    main()
