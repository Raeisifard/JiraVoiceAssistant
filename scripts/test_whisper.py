from pathlib import Path
from time import perf_counter
from faster_whisper import WhisperModel

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models" / "asr" / "faster-whisper-small"
AUDIO_FILE = BASE_DIR / "data" / "audio" / "microphone_48khz.wav"

if not AUDIO_FILE.exists():
    raise FileNotFoundError(f"Audio file not found: {AUDIO_FILE}")

if not MODEL_DIR.exists():
    raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

print("=" * 60)
print("WHISPER SMALL - PERSIAN ASR TEST")
print("=" * 60)

print("\nLoading model...")
start = perf_counter()

model = WhisperModel(
    str(MODEL_DIR),
    device="cpu",
    compute_type="int8",
    cpu_threads=8,
    num_workers=1,
    local_files_only=True,
)

load_time = perf_counter() - start
print(f"Model loaded in: {load_time:.3f} seconds")

print("\nReading audio...")
print("Audio:", AUDIO_FILE)

print("\nRecognizing Persian speech...")
start = perf_counter()

segments, info = model.transcribe(
    str(AUDIO_FILE),
    language="fa",
    task="transcribe",
    beam_size=5,
    vad_filter=False,
    condition_on_previous_text=False,
)

segments = list(segments)
inference_time = perf_counter() - start

recognized_text = " ".join(
    segment.text.strip() for segment in segments
).strip()

audio_duration = info.duration
rtf = inference_time / audio_duration if audio_duration else 0

print("\n" + "=" * 60)
print("RECOGNITION RESULT")
print("=" * 60)

print(recognized_text)

print("\n" + "=" * 60)
print("PERFORMANCE")
print("=" * 60)

print(f"Detected language: {info.language}")
print(f"Language probability: {info.language_probability:.4f}")
print(f"Audio duration: {audio_duration:.2f} seconds")
print(f"Model loading time: {load_time:.3f} seconds")
print(f"Inference time: {inference_time:.3f} seconds")
print(f"RTF: {rtf:.4f}")
print(f"Real-time factor: {1 / rtf:.1f}x" if rtf > 0 else "N/A")

output_file = BASE_DIR / "data" / "audio" / "whisper_result.txt"
output_file.write_text(recognized_text, encoding="utf-8")

print("\nResult saved to:")
print(output_file)
print("=" * 60)
