from pathlib import Path
import hashlib

from huggingface_hub import snapshot_download


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "asr" / "nemotron-farsi"

REPO_ID = "Nimaone/nemotron-asr-streaming-farsi-onnx"
REVISION = "7abad8436a3368b744ca4cafa3a10a82e45797385c"

EXPECTED_FILES = {
    "encoder.int8.onnx": {
        "size": 657601519,
        "sha256": "f3a64644769d295615b9a38a2ce6eed16ab1edb91576f43681a229d97f7592f7",
    },
    "decoder.int8.onnx": {
        "size": 7257753,
        "sha256": "63a0aae2c06567e5f21e2a92ea49219e2784f805b41517004b873c8f53f629a1",
    },
    "joiner.int8.onnx": {
        "size": 1735861,
        "sha256": "84cba1b13ab2b0470c325e020b1db0bbc5c7d67814e9380472e9aeb52870d0b0",
    },
    "tokens.txt": {
        "size": 16062,
        "sha256": "72e55c8fdd2be7fd3ab78c00778cb4708f5b5bceee830bb234e222e90fb0c81a",
    },
}

REPOSITORY_DOCUMENTS = [
    "LICENSE",
    "NOTICE",
    "README_EN",
    "README_FA",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_model() -> None:
    errors = []

    for filename, expected in EXPECTED_FILES.items():
        path = MODEL_DIR / filename

        if not path.is_file():
            errors.append(f"Missing file: {filename}")
            continue

        actual_size = path.stat().st_size
        actual_hash = sha256_file(path)
        file_errors = []

        if actual_size != expected["size"]:
            file_errors.append(
                f"Invalid size: expected {expected['size']}, received {actual_size}"
            )

        if actual_hash != expected["sha256"]:
            file_errors.append("SHA256 mismatch")

        if file_errors:
            errors.extend(
                f"{filename}: {message}" for message in file_errors
            )
        else:
            print(f"Verified: {filename}")

    if errors:
        raise RuntimeError(
            "Model validation failed:\n- " + "\n- ".join(errors)
        )

def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Nemotron Persian ASR")
    print(f"Repository: {REPO_ID}")
    print(f"Revision: {REVISION}")
    print(f"Destination: {MODEL_DIR}")

    snapshot_download(
        repo_id=REPO_ID,
        revision=REVISION,
        local_dir=str(MODEL_DIR),
        allow_patterns=list(EXPECTED_FILES) + REPOSITORY_DOCUMENTS,
    )

    print("\nValidating model files...")
    validate_model()

    print("\nNemotron download and validation completed.")


if __name__ == "__main__":
    main()