import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly
import sherpa_onnx

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models" / "asr" / "persian-zipformer"
AUDIO_DIR = PROJECT_DIR / "data" / "audio"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 15
SAMPLE_RATE = 48000
TARGET_RATE = 16000
DURATION = 20
CHANNELS = 1

print("=" * 60)
print("PERSIAN VOICE ASSISTANT - MICROPHONE TEST")
print("=" * 60)

print("\nMicrophone:")
print(sd.query_devices(DEVICE))

print("\nPrepare to speak...")
for i in range(3, 0, -1):
    print(f"{i}...")
    time.sleep(1)

print("\nRECORDING NOW - SPEAK PERSIAN!")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="float32",
    device=DEVICE
)

sd.wait()

audio = np.asarray(audio[:, 0], dtype=np.float32)

original_file = AUDIO_DIR / "microphone_48khz.wav"
sf.write(str(original_file), audio, SAMPLE_RATE)

print("\nRecording completed.")
print(f"Original audio saved: {original_file}")
print(f"Audio duration: {len(audio) / SAMPLE_RATE:.2f} seconds")

print("\nResampling 48000 Hz -> 16000 Hz...")

audio_16k = resample_poly(audio, up=1, down=3)
audio_16k = np.ascontiguousarray(audio_16k, dtype=np.float32)

resampled_file = AUDIO_DIR / "microphone_16khz.wav"
sf.write(str(resampled_file), audio_16k, TARGET_RATE)

print(f"Resampled audio saved: {resampled_file}")

print("\nLoading ASR model...")

recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
    encoder=str(MODEL_DIR / "encoder.int8.onnx"),
    decoder=str(MODEL_DIR / "decoder.int8.onnx"),
    joiner=str(MODEL_DIR / "joiner.int8.onnx"),
    tokens=str(MODEL_DIR / "tokens.txt"),
    num_threads=4,
    sample_rate=TARGET_RATE,
    feature_dim=80,
    decoding_method="modified_beam_search",
    max_active_paths=4,
)

print("Model ready.")

print("\nRecognizing speech...")

start = time.perf_counter()

stream = recognizer.create_stream()
stream.accept_waveform(TARGET_RATE, audio_16k)
recognizer.decode_stream(stream)

elapsed = time.perf_counter() - start
result = stream.result.text

duration = len(audio_16k) / TARGET_RATE
rtf = elapsed / duration

print("\n" + "=" * 60)
print("RECOGNITION RESULT")
print("=" * 60)

print(result if result else "[No speech recognized]")

print("\n" + "=" * 60)
print("PERFORMANCE")
print("=" * 60)

print(f"Audio duration : {duration:.2f} sec")
print(f"Inference time : {elapsed:.3f} sec")
print(f"RTF            : {rtf:.4f}")

print("=" * 60)
