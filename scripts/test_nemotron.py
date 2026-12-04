from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import sherpa_onnx

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models" / "asr" / "nemotron-farsi"
AUDIO_FILE = BASE_DIR / "data" / "audio" / "microphone_16khz.wav"
OUTPUT_FILE = BASE_DIR / "data" / "audio" / "nemotron_result.txt"

ENCODER = MODEL_DIR / "encoder.int8.onnx"
DECODER = MODEL_DIR / "decoder.int8.onnx"
JOINER = MODEL_DIR / "joiner.int8.onnx"
TOKENS = MODEL_DIR / "tokens.txt"

for path in [ENCODER, DECODER, JOINER, TOKENS, AUDIO_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

print("=" * 60)
print("NEMOTRON PERSIAN ASR - ONNX INT8 TEST")
print("=" * 60)

print("\nSherpa-ONNX version:", sherpa_onnx.__version__)

print("\nLoading model...")
start = perf_counter()

recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
    tokens=str(TOKENS),
    encoder=str(ENCODER),
    decoder=str(DECODER),
    joiner=str(JOINER),
    num_threads=4,
    sample_rate=16000,
    feature_dim=128,
)

load_time = perf_counter() - start
print(f"Model loaded in: {load_time:.3f} seconds")

print("\nReading audio...")
audio, sample_rate = sf.read(
    str(AUDIO_FILE),
    dtype="float32",
)

if audio.ndim == 2:
    audio = audio.mean(axis=1)

if sample_rate != 16000:
    raise ValueError(
        f"Expected 16000 Hz audio, received {sample_rate} Hz"
    )

audio = np.asarray(audio, dtype=np.float32)
audio_duration = len(audio) / sample_rate

print(f"Sample rate: {sample_rate} Hz")
print(f"Duration: {audio_duration:.2f} seconds")
print(f"Samples: {len(audio)}")

print("\nRecognizing Persian speech...")

start = perf_counter()

stream = recognizer.create_stream()
stream.set_option("language", "fa-IR")

stream.accept_waveform(sample_rate, audio)
stream.input_finished()

while recognizer.is_ready(stream):
    recognizer.decode_stream(stream)

result = recognizer.get_result(stream)
inference_time = perf_counter() - start

rtf = inference_time / audio_duration if audio_duration else 0

print("\n" + "=" * 60)
print("RECOGNITION RESULT")
print("=" * 60)

print(result)

print("\n" + "=" * 60)
print("PERFORMANCE")
print("=" * 60)

print(f"Audio duration: {audio_duration:.2f} seconds")
print(f"Model loading time: {load_time:.3f} seconds")
print(f"Inference time: {inference_time:.3f} seconds")
print(f"RTF: {rtf:.4f}")

if rtf > 0:
    print(f"Real-time factor: {1 / rtf:.1f}x")

OUTPUT_FILE.write_text(result, encoding="utf-8")

print("\nResult saved to:")
print(OUTPUT_FILE)
print("=" * 60)
