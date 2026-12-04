from huggingface_hub import snapshot_download
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
model_dir = BASE_DIR / "models" / "asr" / "faster-whisper-medium"

print("Downloading Whisper Medium...")
print("Destination:", model_dir)

snapshot_download(
    repo_id="Systran/faster-whisper-medium",
    local_dir=str(model_dir),
)

print("\nDownload completed successfully.")
print("Model directory:", model_dir)
