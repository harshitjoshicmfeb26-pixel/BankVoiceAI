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

import os
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

ROOT_DIR = Path(__file__).resolve().parent.parent
MINILM_DIR = ROOT_DIR / "local_models" / "multilingual_minilm"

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


if __name__ == "__main__":
    try:
        download_minilm()
        download_face_models()
        print("All required ML models downloaded and verified.")
    except Exception as exc:
        print(f"ERROR: Model setup failed: {exc}", file=sys.stderr)
        sys.exit(1)
