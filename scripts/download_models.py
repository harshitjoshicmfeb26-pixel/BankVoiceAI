"""
Reproducible model downloader for NidhiVani AI (AWS EC2 / Docker deployment).

Downloads and verifies:
1. Dense multilingual RAG embedding model:
   sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 -> local_models/multilingual_minilm
2. Face recognition models (cached in HF_HOME):
   biometric-ai-lab/Face_Recognition (revision 89cf83c08cbcaa44dfa5c0787db2765a7c07afd8)
   - pytorch_model.bin (~504.6 MB)
   - yolov8s-face-lindevs.onnx (~42.7 MB)
"""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT_DIR = Path(__file__).resolve().parent.parent
MINILM_DIR = ROOT_DIR / "local_models" / "multilingual_minilm"
ANTISPOOF_DIR = ROOT_DIR / "local_models" / "antispoof"

MINILM_REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FACE_REPO = "biometric-ai-lab/Face_Recognition"
FACE_REVISION = "89cf83c08cbcaa44dfa5c0787db2765a7c07afd8"
FACE_FILES = ["pytorch_model.bin", "yolov8s-face-lindevs.onnx"]

YUNET_REPO = "opencv/face_detection_yunet"
YUNET_REVISION = "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"

SFACE_REPO = "opencv/face_recognition_sface"
SFACE_REVISION = "3d7082438a6e4551e840c9b2bb60b71e8da4b524"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"

ANTISPOOF_REPO = "minivision-ai/Silent-Face-Anti-Spoofing"
ANTISPOOF_REVISION = "b6d5f04ad78778917853b25c778acef6d5626d15"
ANTISPOOF_FILES = {
    "2.7_80x80_MiniFASNetV2.pth": "a5eb02e1843f19b5386b953cc4c9f011c3f985d0ee2bb9819eea9a142099bec0",
    "4_0_0_80x80_MiniFASNetV1SE.pth": "84ee1d37d96894d5e82de5a57df044ef80a58be2b218b5ed7cdfd875ec2f5990",
}


def download_minilm() -> None:
    print(f"[1/2] Ensuring multilingual MiniLM model at {MINILM_DIR}...")
    MINILM_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MINILM_REPO,
        local_dir=str(MINILM_DIR),
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "modules.json",
            "sentencepiece.bpe.model",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
    )
    required = ["config.json", "model.safetensors", "tokenizer_config.json"]
    missing = [f for f in required if not (MINILM_DIR / f).exists()]
    if missing:
        raise RuntimeError(f"MiniLM download incomplete, missing files: {missing}")
    weights_mb = (MINILM_DIR / "model.safetensors").stat().st_size / (1024 * 1024)
    print(f"      Verified MiniLM weights: {weights_mb:.1f} MB")


def download_face_models() -> None:
    print(f"[2/2] Pre-caching Face Recognition models (legacy + YuNet + SFace)...")
    targets = [(FACE_REPO, f, FACE_REVISION) for f in FACE_FILES] + [
        (YUNET_REPO, YUNET_FILE, YUNET_REVISION),
        (SFACE_REPO, SFACE_FILE, SFACE_REVISION),
    ]
    total_bytes = 0
    for repo_id, filename, revision in targets:
        path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=revision,
            )
        )
        if not path.exists():
            raise RuntimeError(f"Failed to download {repo_id}/{filename}")
        size_mb = path.stat().st_size / (1024 * 1024)
        total_bytes += path.stat().st_size
        print(f"      Cached {repo_id} @ {revision[:8]} / {filename}: {size_mb:.1f} MB -> {path}")
    print(f"      Total Face model cache: {total_bytes / (1024 * 1024):.1f} MB")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_antispoof_models() -> dict[str, Path]:
    print(f"[3/3] Ensuring Silent-Face-Anti-Spoofing weights ({ANTISPOOF_REPO} @ {ANTISPOOF_REVISION[:8]})...")
    ANTISPOOF_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for filename, expected_sha256 in ANTISPOOF_FILES.items():
        dest = ANTISPOOF_DIR / filename
        if dest.is_file() and _sha256_file(dest).lower() == expected_sha256.lower():
            print(f"      Verified existing {filename} (SHA-256 OK)")
            paths[filename] = dest
            continue

        url = (
            f"https://raw.githubusercontent.com/{ANTISPOOF_REPO}/"
            f"{ANTISPOOF_REVISION}/resources/anti_spoof_models/{filename}"
        )
        tmp = dest.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        actual_sha256 = _sha256_file(tmp)
        if actual_sha256.lower() != expected_sha256.lower():
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected_sha256}, got {actual_sha256}"
            )
        tmp.replace(dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"      Downloaded {filename}: {size_mb:.2f} MB (SHA-256 verified) -> {dest}")
        paths[filename] = dest
    return paths


if __name__ == "__main__":
    try:
        download_minilm()
        download_face_models()
        download_antispoof_models()
        print("All required ML models downloaded and verified.")
    except Exception as exc:
        print(f"ERROR: Model setup failed: {exc}", file=sys.stderr)
        sys.exit(1)
