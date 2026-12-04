import time
import shutil
from pathlib import Path

import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "data" / "audio"
BACKUP_DIR = ROOT / "data" / "benchmark" / "previous_recording"

DEVICE = 15
SAMPLE_RATE = 48000
DURATION = 130

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

original_48 = AUDIO_DIR / "microphone_48khz.wav"
original_16 = AUDIO_DIR / "microphone_16khz.wav"

for path in (original_48, original_16):
    if path.exists():
        shutil.copy2(path, BACKUP_DIR / path.name)

print("JIRA PERSIAN ASR - FINAL BENCHMARK")
print("----------------------------------")
print(f"Input device: {DEVICE}")
print(f"Sample rate: {SAMPLE_RATE} Hz")
print(f"Duration: {DURATION} seconds")
print()
print("متن آزمون را آماده داشته باش.")
input("برای شروع ضبط Enter را بزن...")
print("ضبط تا ۲ ثانیه دیگر شروع می‌شود...")
time.sleep(2)

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32",
    device=DEVICE
)

print("در حال ضبط... متن را با سرعت طبیعی بخوان.")
sd.wait()
print("ضبط تمام شد.")

audio = audio.reshape(-1)

path_48 = AUDIO_DIR / "microphone_48khz.wav"
path_16 = AUDIO_DIR / "microphone_16khz.wav"

sf.write(path_48, audio, SAMPLE_RATE)

audio_16 = resample_poly(audio, up=1, down=3)
sf.write(path_16, audio_16, 16000)

print()
print("فایل‌ها ذخیره شدند:")
print(path_48)
print(path_16)
print(f"مدت فایل ۱۶ کیلوهرتز: {len(audio_16) / 16000:.2f} seconds")
print(f"حداکثر دامنه صدا: {abs(audio).max():.4f}")
print()
print("اکنون هر دو مدل را روی همین فایل ۱۶ کیلوهرتز اجرا کن.")
