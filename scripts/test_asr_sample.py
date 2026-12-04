import time
from pathlib import Path

import sherpa_onnx
import soundfile as sf
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "asr" / "persian-zipformer"

encoder = MODEL_DIR / "encoder.int8.onnx"
decoder = MODEL_DIR / "decoder.int8.onnx"
joiner = MODEL_DIR / "joiner.int8.onnx"
tokens = MODEL_DIR / "tokens.txt"
audio_file = MODEL_DIR / "sample.wav"

required_files = [encoder, decoder, joiner, tokens, audio_file]
for path in required_files:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

print("=" * 60)
print("PERSIAN ASR - SHERPA ONNX")
print("=" * 60)

print("\nLoading model...")
load_start = time.perf_counter()

recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=str(encoder),
    decoder=str(decoder),
    joiner=str(joiner),
    tokens=str(tokens),
    num_threads=4,
    sample_rate=16000,
    feature_dim=80,
    decoding_method="modified_beam_search",
    max_active_paths=4,
)

load_time = time.perf_counter() - load_start
print(f"Model loaded in: {load_time:.3f} seconds")

print("\nReading audio...")
audio, sample_rate = sf.read(str(audio_file), dtype="float32")

if audio.ndim == 2:
    audio = np.mean(audio, axis=1)

audio = np.ascontiguousarray(audio, dtype=np.float32)

duration = len(audio) / sample_rate

print(f"Audio sample rate: {sample_rate} Hz")
print(f"Audio duration: {duration:.2f} seconds")
print(f"Audio samples: {len(audio)}")

if sample_rate != 16000:
    raise ValueError(
        f"Expected 16000 Hz audio, but received {sample_rate} Hz. "
        "Resampling is required before inference."
    )

print("\nRecognizing speech...")
inference_start = time.perf_counter()

stream = recognizer.create_stream()
stream.accept_waveform(sample_rate, audio)
recognizer.decode_stream(stream)

inference_time = time.perf_counter() - inference_start
result = stream.result.text

rtf = inference_time / duration if duration > 0 else 0

print("\n" + "=" * 60)
print("RECOGNITION RESULT")
print("=" * 60)
print(result if result else "[No speech recognized]")

print("\n" + "=" * 60)
print("PERFORMANCE")
print("=" * 60)
print(f"Model load time : {load_time:.3f} sec")
print(f"Inference time  : {inference_time:.3f} sec")
print(f"Audio duration  : {duration:.3f} sec")
print(f"RTF             : {rtf:.4f}")
print("=" * 60)
