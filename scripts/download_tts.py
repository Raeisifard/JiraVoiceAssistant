from pathlib import Path
import hashlib
import shutil
import tempfile
import urllib.request

from huggingface_hub import hf_hub_download, snapshot_download


BASE_DIR = Path(__file__).resolve().parent.parent
TTS_ROOT = BASE_DIR / "third_party" / "persian_tts"
ONNX_DIR = TTS_ROOT / "model" / "onnx"
V2_DIR = TTS_ROOT / "model" / "v2"
VOICE_DIR = TTS_ROOT / "voices"

ONNX_REPO = "Nimaone/pocket-tts-farsi-v2-onnx"
ONNX_REVISION = "b9a23e69be8ece0f67a55c015491ded9c61f4a82"

NORMALIZER_REPO = "mehdi-hf/pocket-tts-farsi-v2"
NORMALIZER_REVISION = "a5918077102328494598234ad385fe7ff7f3c898"
TOKENIZER_REVISION = "3374811523f59f58afaea587b983c1b5f2a01541"

VOICE_URL = (
    "https://raw.githubusercontent.com/nimaone/persian_tts/"
    "660adffa554ee3fe248d6fa3a10a82e45797385c/"
    "voices/female_narration.wav"
)

EXPECTED_FILES = {
    "model/onnx/decode_state_init.npz": (
        16843958,
        "62eb32c8d1a83010e23cff40827d1fafd49c6a97ba21ccdcc9b8fa228f6afe26",
    ),
    "model/onnx/flow_lm_step.onnx": (
        850237,
        "9c106f0c7668e1530ba67d85d102575f1072a430700834dd89822e87a8b2ae99",
    ),
    "model/onnx/flow_lm_step.onnx.data": (
        341311488,
        "9e96f2765b2d382c2d026efa5e7945784e2e48c1c64d2c93b93027c810e9b43f",
    ),
    "model/onnx/g2p_decoder.onnx": (
        436473,
        "fa80894dbe8fbc353356af8c589bb0a12181a56404540eadbcd2a462917a0e69",
    ),
    "model/onnx/g2p_decoder.onnx.data": (
        20462336,
        "d0162d6d54eddc1b7f879d97797e131507e5f53568a74bbc38be9f51ab6f95d7",
    ),
    "model/onnx/g2p_encoder.onnx": (
        13429334,
        "00881d15876c54c8e49e2ed95579468dfc2387fd43060a93de7209087edbe2bd",
    ),
    "model/onnx/mimi_decoder_step_kv.onnx": (
        637846,
        "1058f97ddc1eaf97a410d38160ab4d20519ccec916c262f1c3cac63ba355bbac",
    ),
    "model/onnx/mimi_decoder_step_kv.onnx.data": (
        41222144,
        "b85e3aef8fbe9d8981900a6148f5aaf12a38efa3a71aa5b93ffc06098cc938f5",
    ),
    "model/onnx/mimi_encoder.onnx": (
        401224,
        "5cf6de01264713069cccf2c3184ab2eda9f331cf466d9717a09246650d2beb72",
    ),
    "model/onnx/mimi_encoder.onnx.data": (
        39059456,
        "5b9cb71ad22714f4e89638d99e463f5db982d9b99840c466233463967ed9d90c",
    ),
    "model/onnx/weights.npz": (
        16524808,
        "cc365f19311301e5cb54537a4c8efd815ac4dc7783d7f96475a73c3e665fa329",
    ),
    "model/v2/tokenizer_ph.model": (
        301825,
        "603a537ad7d369aa7077b6c0fd20aaad86658448e59c4d1b0050e4c01a22fbed",
    ),
    "model/v2/normalize_fa.py": (
        14437,
        "9cd06ea71dff9666edb521bd01481cab7a7d78aa345303c99b1b1d4b557391a5",
    ),
    "voices/female_narration.wav": (
        237390,
        "d61a7b30bf993953088517f20233b8dbeee4266065e692ef56620448fa07df7e",
    ),
}

ONNX_REPOSITORY_FILES = [
    "decode_state_init.npz",
    "flow_lm_step.onnx",
    "flow_lm_step.onnx.data",
    "g2p_decoder.onnx",
    "g2p_decoder.onnx.data",
    "g2p_encoder.onnx",
    "mimi_decoder_step_kv.onnx",
    "mimi_decoder_step_kv.onnx.data",
    "mimi_encoder.onnx",
    "mimi_encoder.onnx.data",
    "weights.npz",
    "manifest.json",
    ".gitattributes",
    "README.md",
    "README_FA.md",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def verify_file(relative_path: str) -> None:
    expected_size, expected_hash = EXPECTED_FILES[relative_path]
    path = TTS_ROOT / relative_path

    if not path.is_file():
        raise RuntimeError(f"Missing required file: {relative_path}")

    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Invalid size for {relative_path}: "
            f"expected {expected_size}, received {actual_size}"
        )

    actual_hash = sha256_file(path)
    if actual_hash != expected_hash:
        raise RuntimeError(f"SHA256 mismatch: {relative_path}")

    print(f"Verified: {relative_path}")


def copy_downloaded_file(source: str, relative_path: str) -> None:
    destination = TTS_ROOT / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_suffix(destination.suffix + ".download")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def download_huggingface_file(
    repo_id: str,
    filename: str,
    revision: str,
    relative_path: str,
    cache_dir: str,
) -> None:
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        cache_dir=cache_dir,
    )
    copy_downloaded_file(downloaded, relative_path)


def download_voice() -> None:
    destination = TTS_ROOT / "voices" / "female_narration.wav"
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_suffix(".wav.download")
    request = urllib.request.Request(
        VOICE_URL,
        headers={"User-Agent": "JiraVoiceAssistant-AssetDownloader/1.0"},
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        with temporary.open("wb") as output:
            shutil.copyfileobj(response, output)

    temporary.replace(destination)


def main() -> None:
    TTS_ROOT.mkdir(parents=True, exist_ok=True)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    V2_DIR.mkdir(parents=True, exist_ok=True)
    VOICE_DIR.mkdir(parents=True, exist_ok=True)

    print("========== POCKET-TTS ASSET DOWNLOAD ==========")
    print(f"Destination: {TTS_ROOT}")
    print(f"ONNX revision: {ONNX_REVISION}")

    with tempfile.TemporaryDirectory(prefix="jira-tts-onnx-") as onnx_temp:
        snapshot_download(
            repo_id=ONNX_REPO,
            revision=ONNX_REVISION,
            local_dir=onnx_temp,
            allow_patterns=ONNX_REPOSITORY_FILES,
        )

        for filename in ONNX_REPOSITORY_FILES:
            downloaded = Path(onnx_temp) / filename
            if not downloaded.is_file():
                raise RuntimeError(f"Missing file in ONNX repository: {filename}")

            destination = ONNX_DIR / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(downloaded, destination)
            print(f"Downloaded: model/onnx/{filename}")

    with tempfile.TemporaryDirectory(prefix="jira-tts-download-") as temp:
        print("\nDownloading tokenizer...")
        download_huggingface_file(
            NORMALIZER_REPO,
            "tokenizer_ph.model",
            TOKENIZER_REVISION,
            "model/v2/tokenizer_ph.model",
            temp,
        )

        print("Downloading Persian normalizer...")
        download_huggingface_file(
            NORMALIZER_REPO,
            "normalize_fa.py",
            NORMALIZER_REVISION,
            "model/v2/normalize_fa.py",
            temp,
        )

    print("\nDownloading voice sample...")
    download_voice()

    print("\n========== SHA256 VALIDATION ==========")
    for relative_path in EXPECTED_FILES:
        verify_file(relative_path)

    print("\nPocket-TTS assets downloaded and verified successfully.")


if __name__ == "__main__":
    main()