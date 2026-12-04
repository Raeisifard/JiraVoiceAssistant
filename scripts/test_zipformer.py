import time
from pathlib import Path

import sherpa_onnx
import soundfile as sf
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "asr" / "persian-zipformer"
AUDIO_FILE = ROOT / "data" / "audio" / "microphone_16khz.wav"

ENCODER = MODEL_DIR / "encoder.int8.onnx"
DECODER = MODEL_DIR / "decoder.int8.onnx"
JOINER = MODEL_DIR / "joiner.int8.onnx"
TOKENS = MODEL_DIR / "tokens.txt"

print("=" * 60)
print("PERSIAN ZIPFORMER - FINAL JIRA ASR BENCHMARK")
print("=" * 60)

# Validate files
required_files = [ENCODER, DECODER, JOINER, TOKENS, AUDIO_FILE]

for file in required_files:
    if not file.exists():
        raise FileNotFoundError(f"File not found: {file}")

print("\nLoading model...")

load_start = time.perf_counter()

recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=str(ENCODER),
    decoder=str(DECODER),
    joiner=str(JOINER),
    tokens=str(TOKENS),
    num_threads=4,
    sample_rate=16000,
    feature_dim=80,
    decoding_method="modified_beam_search",
    max_active_paths=4,
)

load_time = time.perf_counter() - load_start

print(f"Model loaded in: {load_time:.3f} seconds")

print("\nReading audio...")

audio, sample_rate = sf.read(AUDIO_FILE, dtype="float32")

if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

if sample_rate != 16000:
    raise ValueError(
        f"Expected 16000 Hz audio, received {sample_rate} Hz"
    )

audio_duration = len(audio) / sample_rate

print(f"Audio sample rate: {sample_rate} Hz")
print(f"Audio duration: {audio_duration:.2f} seconds")
print(f"Audio samples: {len(audio)}")

print("\nRecognizing Persian speech...")

stream = recognizer.create_stream()
stream.accept_waveform(sample_rate, audio)

start_time = time.perf_counter()

recognizer.decode_stream(stream)

inference_time = time.perf_counter() - start_time

recognized_text = stream.result.text

rtf = inference_time / audio_duration
speed = audio_duration / inference_time if inference_time > 0 else 0

print("\n" + "=" * 60)
print("RECOGNITION RESULT")
print("=" * 60)

print(recognized_text)

print("\n" + "=" * 60)
print("PERFORMANCE")
print("=" * 60)

print(f"Model loading time : {load_time:.3f} seconds")
print(f"Inference time     : {inference_time:.3f} seconds")
print(f"Audio duration     : {audio_duration:.2f} seconds")
print(f"RTF                : {rtf:.4f}")
print(f"Realtime speed     : {speed:.2f}x")

print("\nBenchmark completed successfully.")

