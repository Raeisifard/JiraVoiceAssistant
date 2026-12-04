from pathlib import Path
from huggingface_hub import snapshot_download

BASE_DIR = Path(__file__).resolve().parent.parent
model_dir = BASE_DIR / "models" / "asr" / "faster-whisper-small"
model_dir.mkdir(parents=True, exist_ok=True)

print("Downloading Whisper Small...")
print("Destination:", model_dir)

snapshot_download(
    repo_id="Systran/faster-whisper-small",
    local_dir=str(model_dir),
)

print("\nDownload completed.")
print("Model directory:", model_dir)
