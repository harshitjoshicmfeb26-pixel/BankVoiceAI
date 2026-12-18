import argparse
import itertools
import os
import sys
import time
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.datasets import fetch_lfw_pairs

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inference import (
    FACE_MODEL_REVISION,
    FACE_MODEL_VERSION,
    SFACE_MODEL_VERSION,
    SFACE_REVISION,
    YUNET_REVISION,
    FaceAnalysis,
    NoFaceDetectedError,
    SFaceAnalysis,
    cosine_similarity_from_embeddings,
)
from utils import DEFAULT_FACE_MATCH_THRESHOLD


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_lfw_downloaded(data_dir: Path) -> tuple[Path, Path]:
    """Download LFW via sklearn if missing, and return verified (lfw_funneled_dir, pairs_txt)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    lfw_home = data_dir / "lfw_home"
    lfw_funneled = lfw_home / "lfw_funneled"
    pairs_txt = lfw_home / "pairs.txt"

    if not lfw_funneled.exists() or not pairs_txt.exists():
        print(f"Downloading LFW (10_folds) into {data_dir} ...")
        try:
            fetch_lfw_pairs(
                subset="10_folds",
                data_home=str(data_dir),
                funneled=True,
                color=True,
                download_if_missing=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to download LFW dataset via scikit-learn: {exc}") from exc

    if not lfw_funneled.is_dir():
        raise FileNotFoundError(f"Expected lfw_funneled directory not found: {lfw_funneled}")
    if not pairs_txt.is_file():
        raise FileNotFoundError(f"Expected pairs.txt file not found: {pairs_txt}")

    return lfw_funneled, pairs_txt


def _lfw_image_relpath(person: str, number_str: str) -> str:
    idx = int(number_str)
    return f"{person}/{person}_{idx:04d}.jpg"


def parse_lfw_pairs(pairs_txt: Path, lfw_funneled: Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Parse standard LFW pairs.txt into (genuine_pairs, impostor_pairs) of relative paths."""
    genuine: list[tuple[str, str]] = []
    impostor: list[tuple[str, str]] = []

    with pairs_txt.open("r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]

    if not lines:
        raise ValueError(f"Empty pairs file: {pairs_txt}")

    # First line is header: "<num_folds>\t<pairs_per_fold>"
    header_parts = lines[0].split()
    start_idx = 1 if len(header_parts) == 2 and header_parts[0].isdigit() else 0

    for line in lines[start_idx:]:
        parts = line.split()
        if len(parts) == 3:
            name, n1, n2 = parts
            p1 = _lfw_image_relpath(name, n1)
            p2 = _lfw_image_relpath(name, n2)
            genuine.append((p1, p2))
        elif len(parts) == 4:
            name1, n1, name2, n2 = parts
            p1 = _lfw_image_relpath(name1, n1)
            p2 = _lfw_image_relpath(name2, n2)
            impostor.append((p1, p2))
        else:
            raise ValueError(f"Unexpected line format in {pairs_txt}: {line!r}")

    for p1, p2 in genuine + impostor:
        if not (lfw_funneled / p1).is_file():
            raise FileNotFoundError(f"Missing LFW image: {lfw_funneled / p1}")
        if not (lfw_funneled / p2).is_file():
            raise FileNotFoundError(f"Missing LFW image: {lfw_funneled / p2}")

    return genuine, impostor


def load_embedding_cache(cache_path: Path, expected_version: str) -> dict[str, Optional[np.ndarray]]:
    """Load cached embeddings keyed by relative path. None value indicates NoFaceDetectedError."""
    if not cache_path.is_file():
        return {}
    try:
        with np.load(cache_path, allow_pickle=False) as data:
            cached_version = str(data["model_version"].item()) if "model_version" in data else ""
            if cached_version != expected_version:
                print(
                    f"Ignoring cache {cache_path} (version {cached_version!r} != {expected_version!r})."
                )
                return {}
            keys = data["keys"].tolist()
            embeddings = data["embeddings"]
            valid = data["valid"]
            cache: dict[str, Optional[np.ndarray]] = {}
            for key, emb, is_valid in zip(keys, embeddings, valid):
                cache[str(key)] = np.array(emb, dtype=np.float32) if bool(is_valid) else None
            return cache
    except Exception as exc:
        print(f"Warning: could not read cache {cache_path}: {exc}")
        return {}


def save_embedding_cache(cache_path: Path, cache: dict[str, Optional[np.ndarray]], model_version: str) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(cache.keys())
    n = len(keys)
    emb_dim = next((int(v.shape[0]) for v in cache.values() if v is not None), 0)
    embeddings = np.zeros((n, emb_dim), dtype=np.float32)
    valid = np.zeros((n,), dtype=bool)
    for i, key in enumerate(keys):
        vec = cache[key]
        if vec is not None:
            embeddings[i] = vec
            valid[i] = True

    tmp_path = cache_path.with_suffix(".tmp.npz")
    with open(tmp_path, "wb") as fh:
        np.savez_compressed(
            fh,
            model_version=np.array(model_version),
            keys=np.array(keys),
            embeddings=embeddings,
            valid=valid,
        )
    os.replace(tmp_path, cache_path)


def compute_unique_embeddings(
    unique_relpaths: list[str],
    lfw_funneled: Path,
    cache_path: Path,
    analyzer,
    model_version: str,
    batch_size: int = 32,
) -> tuple[dict[str, Optional[np.ndarray]], Optional[float]]:
    cache = load_embedding_cache(cache_path, model_version)
    missing = [p for p in unique_relpaths if p not in cache]
    print(
        f"Unique images needed: {len(unique_relpaths)} "
        f"(cache hits: {len(unique_relpaths) - len(missing)}, to compute: {len(missing)})"
    )
    if not missing:
        return cache, None

    if getattr(analyzer, "device", None) == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 8))

    start = time.perf_counter()
    processed = 0
    can_batch = batch_size > 1 and hasattr(analyzer, "yolo") and hasattr(analyzer, "model")

    if not can_batch:
        progress_step = 500 if len(missing) >= 1000 else 100
        for rel in missing:
            img_path = lfw_funneled / rel
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                try:
                    vec = analyzer.embed(rgb)
                    cache[rel] = np.asarray(vec, dtype=np.float32)
                except NoFaceDetectedError:
                    cache[rel] = None
            processed += 1
            if processed % progress_step == 0 or processed == len(missing):
                elapsed = time.perf_counter() - start
                rate = processed / elapsed if elapsed > 0 else 0.0
                remaining = (len(missing) - processed) / rate if rate > 0 else 0.0
                print(
                    f"  Embedded {processed}/{len(missing)} images "
                    f"({rate:.2f} img/s, elapsed {elapsed:.1f}s, eta {remaining:.1f}s)"
                )
            if processed % 500 == 0:
                save_embedding_cache(cache_path, cache, model_version)
    else:
        for chunk_start in range(0, len(missing), batch_size):
            chunk_rels = missing[chunk_start : chunk_start + batch_size]
            valid_rels: list[str] = []
            tensors = []
            for rel in chunk_rels:
                img_path = lfw_funneled / rel
                with Image.open(img_path) as im:
                    rgb = im.convert("RGB")
                    face_crop = analyzer.yolo.detect_extract_face(rgb, expand_ratio=0.01)
                    if face_crop is None:
                        cache[rel] = None
                    else:
                        valid_rels.append(rel)
                        tensors.append(analyzer.transform(face_crop))

            if tensors:
                batch_tensor = torch.stack(tensors).to(analyzer.device)
                with torch.inference_mode():
                    embs = analyzer.model(batch_tensor).detach().cpu().numpy()
                for rel, vec in zip(valid_rels, embs):
                    cache[rel] = np.asarray(vec, dtype=np.float32)

            processed += len(chunk_rels)
            elapsed = time.perf_counter() - start
            rate = processed / elapsed if elapsed > 0 else 0.0
            remaining = (len(missing) - processed) / rate if rate > 0 else 0.0
            if processed % (batch_size * 3) == 0 or processed == len(missing) or processed <= batch_size:
                print(
                    f"  Embedded {processed}/{len(missing)} images "
                    f"({rate:.2f} img/s, elapsed {elapsed:.1f}s, eta {remaining:.1f}s)"
                )
            if processed % (batch_size * 5) == 0:
                save_embedding_cache(cache_path, cache, model_version)

    total_embed_sec = time.perf_counter() - start
    save_embedding_cache(cache_path, cache, model_version)
    return cache, total_embed_sec / len(missing)


def score_pairs(
    pairs: list[tuple[str, str]],
    embeddings: dict[str, Optional[np.ndarray]],
) -> tuple[np.ndarray, int]:
    scores: list[float] = []
    skipped = 0
    for p1, p2 in pairs:
        e1 = embeddings.get(p1)
        e2 = embeddings.get(p2)
        if e1 is None or e2 is None:
            skipped += 1
            continue
        scores.append(cosine_similarity_from_embeddings(e1, e2))
    return np.asarray(scores, dtype=np.float64), skipped


def summarize_scores(scores: np.ndarray) -> dict[str, float]:
    if len(scores) == 0:
        return {"count": 0, "min": float("nan"), "p5": float("nan"), "median": float("nan"), "p95": float("nan"), "max": float("nan")}
    p5, p50, p95 = np.percentile(scores, [5, 50, 95])
    return {
        "count": int(len(scores)),
        "min": float(np.min(scores)),
        "p5": float(p5),
        "median": float(p50),
        "p95": float(p95),
        "max": float(np.max(scores)),
    }


def evaluate_thresholds(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> list[dict]:
    rows = []
    n_gen = len(genuine_scores)
    n_imp = len(impostor_scores)
    for step in range(101):
        t = round(step * 0.01, 2)
        false_accepts = int(np.sum(impostor_scores > t)) if n_imp else 0
        false_rejects = int(np.sum(genuine_scores <= t)) if n_gen else 0
        far = (false_accepts / n_imp) if n_imp else float("nan")
        frr = (false_rejects / n_gen) if n_gen else float("nan")
        rows.append(
            {
                "threshold": t,
                "far": far,
                "frr": frr,
                "false_accepts": false_accepts,
                "false_rejects": false_rejects,
            }
        )
    return rows


def find_operating_points(sweep: list[dict], target_threshold: float = DEFAULT_FACE_MATCH_THRESHOLD) -> dict:
    at_current = min(sweep, key=lambda r: abs(r["threshold"] - target_threshold))
    eer_row = min(sweep, key=lambda r: abs(r["far"] - r["frr"]))
    eer_val = 0.5 * (eer_row["far"] + eer_row["frr"])
    far_1pct = next((r for r in sweep if r["far"] <= 0.01), None)
    far_01pct = next((r for r in sweep if r["far"] <= 0.001), None)
    return {
        "current": at_current,
        "eer_row": eer_row,
        "eer": eer_val,
        "far_1pct": far_1pct,
        "far_01pct": far_01pct,
    }


def evaluate_own_dir(own_dir: Path, analyzer: FaceAnalysis) -> dict:
    if not own_dir.is_dir():
        raise FileNotFoundError(f"--own-dir does not exist or is not a directory: {own_dir}")
    files = sorted(p for p in own_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    embs: list[tuple[str, np.ndarray]] = []
    skipped_images = 0
    for path in files:
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            try:
                embs.append((path.name, np.asarray(analyzer.embed(rgb), dtype=np.float32)))
            except NoFaceDetectedError:
                skipped_images += 1

    pair_scores = [
        cosine_similarity_from_embeddings(e1, e2)
        for (_, e1), (_, e2) in itertools.combinations(embs, 2)
    ]
    arr = np.asarray(pair_scores, dtype=np.float64)
    return {
        "dir": str(own_dir),
        "total_images": len(files),
        "valid_images": len(embs),
        "skipped_images": skipped_images,
        "scores": arr,
        "summary": summarize_scores(arr),
    }


def render_histogram(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    current_threshold: float,
    eer_threshold: float,
    model_version: str,
    plot_path: Path,
) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x_min = min(0.0, float(np.min(impostor_scores)), float(np.min(genuine_scores)))
    bins = np.linspace(x_min, 1.0, 51)
    ax.hist(
        impostor_scores,
        bins=bins,
        alpha=0.55,
        label=f"Different-person / Impostor (n={len(impostor_scores)})",
        color="#d9534f",
        edgecolor="white",
        linewidth=0.4,
    )
    ax.hist(
        genuine_scores,
        bins=bins,
        alpha=0.55,
        label=f"Same-person / Genuine (n={len(genuine_scores)})",
        color="#2b8cbe",
        edgecolor="white",
        linewidth=0.4,
    )
    ax.axvline(
        current_threshold,
        color="#111111",
        linestyle="--",
        linewidth=1.8,
        label=f"Current threshold = {current_threshold:.2f}",
    )
    ax.axvline(
        eer_threshold,
        color="#2e7d32",
        linestyle="-.",
        linewidth=1.8,
        label=f"EER threshold = {eer_threshold:.2f}",
    )
    ax.set_title(f"LFW Cosine Similarity Distribution ({model_version})")
    ax.set_xlabel("Cosine Similarity Score")
    ax.set_ylabel("Pair Count")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def build_markdown_report(
    *,
    backend: str,
    model_version: str,
    model_revision: str,
    lfw_funneled: Path,
    pairs_txt: Path,
    raw_genuine_count: int,
    raw_impostor_count: int,
    limit: Optional[int],
    skipped_genuine: int,
    skipped_impostor: int,
    gen_summary: dict,
    imp_summary: dict,
    sweep: list[dict],
    ops: dict,
    elapsed_sec: float,
    sec_per_image: Optional[float],
    plot_rel: str,
    own_result: Optional[dict],
) -> str:
    n_imp = imp_summary["count"]
    reliability_note = (
        f"With {n_imp} evaluated impostor pairs (standard LFW 10_folds has 3,000 different-person pairs), "
        f"FAR below ~0.1% (~3 false accepts; resolution = {100.0 / n_imp:.4f}% per pair) cannot be measured reliably."
        if n_imp > 0
        else "No impostor pairs evaluated."
    )
    speed_str = f"{sec_per_image:.4f}s/img" if sec_per_image is not None else "N/A (all cached)"

    lines = [
        "# Face Verification Threshold Evaluation Report",
        "",
        "## Run & Dataset Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Backend | `{backend}` |",
        f"| Model version | `{model_version}` (rev `{model_revision}`) |",
        f"| LFW images folder | `{lfw_funneled}` |",
        f"| LFW pairs file | `{pairs_txt}` |",
        f"| Standard pairs in pairs.txt | {raw_genuine_count} same-person, {raw_impostor_count} different-person |",
        f"| Pair limit applied (`--limit`) | {limit if limit is not None else 'None (full dataset)'} |",
        f"| Genuine pairs evaluated / skipped (no face) | {gen_summary['count']} / {skipped_genuine} |",
        f"| Impostor pairs evaluated / skipped (no face) | {imp_summary['count']} / {skipped_impostor} |",
        f"| Embedding speed | {speed_str} |",
        f"| Total runtime | {elapsed_sec:.2f}s |",
        "",
        f"> **Measurement note:** {reliability_note}",
        "",
        "## Cosine Similarity Score Distributions",
        "",
        "| Set | Count | Min | 5th Pct | Median | 95th Pct | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Genuine (same person) | {gen_summary['count']} | {gen_summary['min']:.4f} | "
            f"{gen_summary['p5']:.4f} | {gen_summary['median']:.4f} | "
            f"{gen_summary['p95']:.4f} | {gen_summary['max']:.4f} |"
        ),
        (
            f"| Impostor (different person) | {imp_summary['count']} | {imp_summary['min']:.4f} | "
            f"{imp_summary['p5']:.4f} | {imp_summary['median']:.4f} | "
            f"{imp_summary['p95']:.4f} | {imp_summary['max']:.4f} |"
        ),
        "",
        "## Key Operating Points",
        "",
        "| Operating Point | Threshold | FAR (%) | FRR (%) | False Accepts | False Rejects |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    cur = ops["current"]
    eer_row = ops["eer_row"]
    lines.append(
        f"| Current (`FACE_MATCH_THRESHOLD`) | {cur['threshold']:.2f} | {cur['far'] * 100:.2f}% | "
        f"{cur['frr'] * 100:.2f}% | {cur['false_accepts']} / {imp_summary['count']} | {cur['false_rejects']} / {gen_summary['count']} |"
    )
    lines.append(
        f"| EER (`(FAR+FRR)/2` = {ops['eer'] * 100:.2f}%) | {eer_row['threshold']:.2f} | {eer_row['far'] * 100:.2f}% | "
        f"{eer_row['frr'] * 100:.2f}% | {eer_row['false_accepts']} / {imp_summary['count']} | {eer_row['false_rejects']} / {gen_summary['count']} |"
    )
    if ops["far_1pct"] is not None:
        r = ops["far_1pct"]
        lines.append(
            f"| Lowest threshold with FAR <= 1.0% | {r['threshold']:.2f} | {r['far'] * 100:.2f}% | "
            f"{r['frr'] * 100:.2f}% | {r['false_accepts']} / {imp_summary['count']} | {r['false_rejects']} / {gen_summary['count']} |"
        )
    else:
        lines.append("| Lowest threshold with FAR <= 1.0% | N/A | N/A | N/A | N/A | N/A |")

    if ops["far_01pct"] is not None:
        r = ops["far_01pct"]
        lines.append(
            f"| Lowest threshold with FAR <= 0.1% | {r['threshold']:.2f} | {r['far'] * 100:.2f}% | "
            f"{r['frr'] * 100:.2f}% | {r['false_accepts']} / {imp_summary['count']} | {r['false_rejects']} / {gen_summary['count']} |"
        )
    else:
        lines.append("| Lowest threshold with FAR <= 0.1% | N/A | N/A | N/A | N/A | N/A |")

    lines.extend([
        "",
        "## Threshold Sweep (Selected Points from 0.00 to 1.00)",
        "",
        "| Threshold | FAR (%) | FRR (%) | False Accepts | False Rejects |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    selected = {round(x * 0.05, 2) for x in range(0, 21)} | {
        0.35,
        eer_row["threshold"],
    }
    if ops["far_1pct"]:
        selected.add(ops["far_1pct"]["threshold"])
    if ops["far_01pct"]:
        selected.add(ops["far_01pct"]["threshold"])

    for row in sweep:
        if row["threshold"] in selected:
            lines.append(
                f"| {row['threshold']:.2f} | {row['far'] * 100:.2f}% | {row['frr'] * 100:.2f}% | "
                f"{row['false_accepts']} | {row['false_rejects']} |"
            )

    if own_result is not None:
        s = own_result["summary"]
        lines.extend([
            "",
            f"## Optional Single-Person Directory (`{own_result['dir']}`)",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Images found / valid / skipped | {own_result['total_images']} / {own_result['valid_images']} / {own_result['skipped_images']} |",
            f"| Same-person pairs | {s['count']} |",
            f"| Min / Median / Max score | {s['min']:.4f} / {s['median']:.4f} / {s['max']:.4f} |",
            "",
            "| Candidate Threshold | Own-Dir FRR (%) | False Rejects |",
            "| ---: | ---: | ---: |",
        ])
        own_scores = own_result["scores"]
        for t in sorted(selected):
            fr = int(np.sum(own_scores <= t)) if len(own_scores) else 0
            frr = (fr / len(own_scores) * 100.0) if len(own_scores) else float("nan")
            lines.append(f"| {t:.2f} | {frr:.2f}% | {fr} / {len(own_scores)} |")

    lines.extend([
        "",
        "## Score Distribution Plot",
        "",
        f"![LFW Face Threshold Scores]({plot_rel})",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate face verification cosine similarity threshold on LFW.")
    parser.add_argument(
        "--backend",
        choices=["legacy", "sface"],
        default="legacy",
        help="Face model backend to evaluate (for 'legacy', run 'python scripts/download_models.py --include-legacy' first).",
    )
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "lfw")
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only first N pairs of each kind")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for legacy FaceRecognitionModel forward pass")
    parser.add_argument("--own-dir", type=Path, default=None, help="Optional folder of photos of one person")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--plot", type=Path, default=None)
    args = parser.parse_args()

    backend_defaults = {
        "legacy": {
            "cache": REPO_ROOT / "data" / "lfw_embeddings_cache.npz",
            "report": REPO_ROOT / "reports" / "face_threshold_report.md",
            "plot": REPO_ROOT / "reports" / "face_threshold_scores.png",
            "version": FACE_MODEL_VERSION,
            "revision": FACE_MODEL_REVISION,
            "factory": FaceAnalysis,
        },
        "sface": {
            "cache": REPO_ROOT / "data" / "lfw_embeddings_cache_sface.npz",
            "report": REPO_ROOT / "reports" / "face_threshold_report_sface.md",
            "plot": REPO_ROOT / "reports" / "face_threshold_scores_sface.png",
            "version": SFACE_MODEL_VERSION,
            "revision": f"{SFACE_REVISION} / {YUNET_REVISION}",
            "factory": SFaceAnalysis,
        },
    }[args.backend]

    cache_path = args.cache or backend_defaults["cache"]
    report_path = args.report or backend_defaults["report"]
    plot_path = args.plot or backend_defaults["plot"]
    model_version = backend_defaults["version"]
    model_revision = backend_defaults["revision"]

    total_start = time.perf_counter()
    lfw_funneled, pairs_txt = ensure_lfw_downloaded(args.data_dir)
    raw_genuine, raw_impostor = parse_lfw_pairs(pairs_txt, lfw_funneled)
    print(f"Backend        : {args.backend} ({model_version})")
    print(f"LFW images dir : {lfw_funneled}")
    print(f"LFW pairs file : {pairs_txt}")
    print(f"Standard pairs : {len(raw_genuine)} same-person, {len(raw_impostor)} different-person")

    genuine_pairs = raw_genuine[: args.limit] if args.limit is not None else raw_genuine
    impostor_pairs = raw_impostor[: args.limit] if args.limit is not None else raw_impostor
    if args.limit is not None:
        print(f"Applying --limit {args.limit}: evaluating {len(genuine_pairs)} genuine + {len(impostor_pairs)} impostor pairs")

    unique_paths = sorted({p for pair in (genuine_pairs + impostor_pairs) for p in pair})
    analyzer = backend_defaults["factory"]()
    embeddings, sec_per_image = compute_unique_embeddings(
        unique_paths,
        lfw_funneled,
        cache_path,
        analyzer,
        model_version=model_version,
        batch_size=args.batch_size,
    )

    genuine_scores, skipped_genuine = score_pairs(genuine_pairs, embeddings)
    impostor_scores, skipped_impostor = score_pairs(impostor_pairs, embeddings)
    gen_summary = summarize_scores(genuine_scores)
    imp_summary = summarize_scores(impostor_scores)

    sweep = evaluate_thresholds(genuine_scores, impostor_scores)
    ops = find_operating_points(sweep, target_threshold=DEFAULT_FACE_MATCH_THRESHOLD)

    own_result = evaluate_own_dir(args.own_dir, analyzer) if args.own_dir else None

    elapsed = time.perf_counter() - total_start
    plot_rel = plot_path.name
    render_histogram(
        genuine_scores=genuine_scores,
        impostor_scores=impostor_scores,
        current_threshold=DEFAULT_FACE_MATCH_THRESHOLD,
        eer_threshold=ops["eer_row"]["threshold"],
        model_version=model_version,
        plot_path=plot_path,
    )

    report_md = build_markdown_report(
        backend=args.backend,
        model_version=model_version,
        model_revision=model_revision,
        lfw_funneled=lfw_funneled,
        pairs_txt=pairs_txt,
        raw_genuine_count=len(raw_genuine),
        raw_impostor_count=len(raw_impostor),
        limit=args.limit,
        skipped_genuine=skipped_genuine,
        skipped_impostor=skipped_impostor,
        gen_summary=gen_summary,
        imp_summary=imp_summary,
        sweep=sweep,
        ops=ops,
        elapsed_sec=elapsed,
        sec_per_image=sec_per_image,
        plot_rel=plot_rel,
        own_result=own_result,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    # Console summary
    print("\n=== LFW Threshold Evaluation Summary ===")
    print(f"Backend                : {args.backend}")
    print(f"Model version          : {model_version}")
    print(f"Genuine evaluated/skip : {gen_summary['count']} / {skipped_genuine}")
    print(f"Impostor evaluated/skip: {imp_summary['count']} / {skipped_impostor}")
    if sec_per_image is not None:
        print(f"Seconds per image      : {sec_per_image:.4f}s")
    print(
        f"Genuine scores         : min={gen_summary['min']:.4f}, p5={gen_summary['p5']:.4f}, "
        f"median={gen_summary['median']:.4f}, p95={gen_summary['p95']:.4f}, max={gen_summary['max']:.4f}"
    )
    print(
        f"Impostor scores        : min={imp_summary['min']:.4f}, p5={imp_summary['p5']:.4f}, "
        f"median={imp_summary['median']:.4f}, p95={imp_summary['p95']:.4f}, max={imp_summary['max']:.4f}"
    )
    cur = ops["current"]
    eer_row = ops["eer_row"]
    print(
        f"At threshold {cur['threshold']:.2f}      : FAR={cur['far']*100:.2f}% ({cur['false_accepts']}/{imp_summary['count']}), "
        f"FRR={cur['frr']*100:.2f}% ({cur['false_rejects']}/{gen_summary['count']})"
    )
    print(
        f"EER                    : {ops['eer']*100:.2f}% at threshold {eer_row['threshold']:.2f} "
        f"(FAR={eer_row['far']*100:.2f}%, FRR={eer_row['frr']*100:.2f}%)"
    )
    if ops["far_1pct"] is not None:
        r = ops["far_1pct"]
        print(f"Lowest FAR <= 1%       : threshold={r['threshold']:.2f}, FAR={r['far']*100:.2f}%, FRR={r['frr']*100:.2f}%")
    if ops["far_01pct"] is not None:
        r = ops["far_01pct"]
        print(f"Lowest FAR <= 0.1%     : threshold={r['threshold']:.2f}, FAR={r['far']*100:.2f}%, FRR={r['frr']*100:.2f}%")
    print(
        f"Note                   : With ~{imp_summary['count']} impostor pairs, FAR below ~0.1% cannot be measured reliably."
    )
    if own_result is not None:
        os_sum = own_result["summary"]
        print(
            f"Own dir ({own_result['dir']}): pairs={os_sum['count']} "
            f"(valid={own_result['valid_images']}, skipped={own_result['skipped_images']}), "
            f"min={os_sum['min']:.4f}, median={os_sum['median']:.4f}, max={os_sum['max']:.4f}"
        )
    print(f"Saved report           : {report_path}")
    print(f"Saved plot             : {plot_path}")
    print(f"Total runtime          : {elapsed:.2f}s")


if __name__ == "__main__":
    main()
