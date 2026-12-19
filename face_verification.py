import base64
import io
import logging
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from fastapi.concurrency import run_in_threadpool
from PIL import Image, ImageStat

import utils
from inference import SFACE_MODEL_VERSION, NoFaceDetectedError, cosine_similarity_from_embeddings

_face_logger = logging.getLogger("bankvoiceai.face")

MIN_IMAGE_BRIGHTNESS = 40.0
MIN_FACE_BOX_WIDTH = 80


@dataclass
class FaceVerificationResult:
    identity_passed: bool
    liveness_passed: bool
    best_similarity: Optional[float]
    liveness_score: Optional[float]
    reason: str
    timings: dict[str, float] = field(default_factory=dict)
    real_scores: list[float] = field(default_factory=list)
    threshold: float = 0.0
    enforce: bool = True
    liveness_min: float = 0.5
    image_size: Optional[tuple[int, int]] = None
    avg_brightness: Optional[float] = None
    best_box_w: Optional[int] = None


def decode_base64_image(raw_b64: str) -> Image.Image:
    if not raw_b64 or not isinstance(raw_b64, str):
        raise ValueError("Empty image payload")
    payload = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
    if not payload.strip():
        raise ValueError("Empty image payload")
    img_bytes = base64.b64decode(payload, validate=True)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def compute_image_brightness(img: Image.Image) -> float:
    stat = ImageStat.Stat(img.convert("L"))
    return float(stat.mean[0])


def extract_face_with_box(analyzer, img: Image.Image) -> tuple[list[float], list[float], np.ndarray]:
    """Extract normalized face embedding plus BGR image and [x, y, w, h] box for passive anti-spoofing."""
    if hasattr(analyzer, "extract_face"):
        res = analyzer.extract_face(img)
        return res["embedding"], res["face_box"], res["bgr"]

    embedding = analyzer.embed(img)
    rgb = np.asarray(img.convert("RGB"))
    bgr = rgb[:, :, ::-1].copy()
    return embedding, [0.0, 0.0, float(img.width), float(img.height)], bgr


def _default_analyzer_getter():
    import routers.auth as auth_router
    return auth_router.get_face_analyzer()


def _default_liveness_getter():
    import routers.auth as auth_router
    return auth_router.get_passive_liveness_checker()


async def verify_face_frames(
    session,
    user,
    frames: list[str],
    *,
    analyzer_getter: Optional[Callable[[], object]] = None,
    liveness_getter: Optional[Callable[[], object]] = None,
) -> FaceVerificationResult:
    """
    Decodes frames, checks brightness, extracts SFace embeddings, enforces MIN_FACE_BOX_WIDTH,
    and runs PassiveLivenessChecker. Never modifies lockout state or raises HTTPException.
    """
    del session  # Kept in signature for uniform verification context
    start_time = time.perf_counter()

    threshold = utils.FACE_MATCH_THRESHOLD
    enforce = utils.PASSIVE_LIVENESS_ENFORCE
    min_score = utils.PASSIVE_LIVENESS_MIN_SCORE

    t0 = time.perf_counter()
    try:
        decoded_frames = [decode_base64_image(raw_frame) for raw_frame in frames]
    except Exception:
        total_ms = (time.perf_counter() - start_time) * 1000.0
        return FaceVerificationResult(
            identity_passed=False,
            liveness_passed=False,
            best_similarity=None,
            liveness_score=None,
            reason="invalid_image",
            timings={"total_ms": total_ms},
            threshold=threshold,
            enforce=enforce,
            liveness_min=min_score,
        )
    decode_ms = (time.perf_counter() - t0) * 1000.0

    brightnesses = [compute_image_brightness(img) for img in decoded_frames]
    avg_brightness = sum(brightnesses) / len(brightnesses) if brightnesses else 0.0
    sample_img = decoded_frames[0]
    image_size = (sample_img.width, sample_img.height)
    dark_count = sum(1 for b in brightnesses if b < MIN_IMAGE_BRIGHTNESS)
    if dark_count > len(decoded_frames) / 2:
        total_ms = (time.perf_counter() - start_time) * 1000.0
        return FaceVerificationResult(
            identity_passed=False,
            liveness_passed=False,
            best_similarity=None,
            liveness_score=None,
            reason="too_dark",
            timings={"decode_ms": decode_ms, "total_ms": total_ms},
            threshold=threshold,
            enforce=enforce,
            liveness_min=min_score,
            image_size=image_size,
            avg_brightness=avg_brightness,
        )

    username_clean = (getattr(user, "username", "") or "").lower().strip()
    if user is None or user.face_embedding is None or user.face_model_version != SFACE_MODEL_VERSION:
        total_ms = (time.perf_counter() - start_time) * 1000.0
        return FaceVerificationResult(
            identity_passed=False,
            liveness_passed=False,
            best_similarity=None,
            liveness_score=None,
            reason="no_current_embedding",
            timings={"decode_ms": decode_ms, "total_ms": total_ms},
            threshold=threshold,
            enforce=enforce,
            liveness_min=min_score,
            image_size=image_size,
            avg_brightness=avg_brightness,
        )

    get_analyzer = analyzer_getter or _default_analyzer_getter
    get_liveness = liveness_getter or _default_liveness_getter

    try:
        analyzer = await run_in_threadpool(get_analyzer)
    except Exception:
        _face_logger.exception("Error loading local SFaceAnalysis model")
        total_ms = (time.perf_counter() - start_time) * 1000.0
        return FaceVerificationResult(
            identity_passed=False,
            liveness_passed=False,
            best_similarity=None,
            liveness_score=None,
            reason="model_unavailable",
            timings={"decode_ms": decode_ms, "total_ms": total_ms},
            threshold=threshold,
            enforce=enforce,
            liveness_min=min_score,
            image_size=image_size,
            avg_brightness=avg_brightness,
        )

    t_extract = time.perf_counter()
    extracted: list[dict] = []
    try:
        for img in decoded_frames:
            try:
                embedding, face_box, bgr = await run_in_threadpool(extract_face_with_box, analyzer, img)
            except NoFaceDetectedError:
                continue
            extracted.append(
                {
                    "similarity": cosine_similarity_from_embeddings(user.face_embedding, embedding),
                    "face_box": face_box,
                    "box_w": max(1, int(round(float(face_box[2])))),
                    "bgr": bgr,
                }
            )
    except Exception:
        _face_logger.exception("Local face match error for user '%s'", username_clean)
        extract_ms = (time.perf_counter() - t_extract) * 1000.0
        total_ms = (time.perf_counter() - start_time) * 1000.0
        return FaceVerificationResult(
            identity_passed=False,
            liveness_passed=False,
            best_similarity=None,
            liveness_score=None,
            reason="model_error",
            timings={"decode_ms": decode_ms, "extract_ms": extract_ms, "total_ms": total_ms},
            threshold=threshold,
            enforce=enforce,
            liveness_min=min_score,
            image_size=image_size,
            avg_brightness=avg_brightness,
        )
    extract_ms = (time.perf_counter() - t_extract) * 1000.0

    if not extracted:
        total_ms = (time.perf_counter() - start_time) * 1000.0
        return FaceVerificationResult(
            identity_passed=False,
            liveness_passed=False,
            best_similarity=None,
            liveness_score=None,
            reason="no_face_detected",
            timings={"decode_ms": decode_ms, "extract_ms": extract_ms, "total_ms": total_ms},
            threshold=threshold,
            enforce=enforce,
            liveness_min=min_score,
            image_size=image_size,
            avg_brightness=avg_brightness,
        )

    best_idx = max(range(len(extracted)), key=lambda idx: extracted[idx]["similarity"])
    best_frame = extracted[best_idx]
    best_similarity = best_frame["similarity"]
    best_box_w = best_frame["box_w"]

    if best_box_w < MIN_FACE_BOX_WIDTH:
        total_ms = (time.perf_counter() - start_time) * 1000.0
        return FaceVerificationResult(
            identity_passed=False,
            liveness_passed=False,
            best_similarity=best_similarity,
            liveness_score=None,
            reason="face_too_small",
            timings={"decode_ms": decode_ms, "extract_ms": extract_ms, "total_ms": total_ms},
            threshold=threshold,
            enforce=enforce,
            liveness_min=min_score,
            image_size=image_size,
            avg_brightness=avg_brightness,
            best_box_w=best_box_w,
        )

    t_live = time.perf_counter()
    try:
        liveness_checker = await run_in_threadpool(get_liveness)
    except Exception:
        if enforce:
            _face_logger.exception("Error loading PassiveLivenessChecker while enforce is on")
            liveness_ms = (time.perf_counter() - t_live) * 1000.0
            total_ms = (time.perf_counter() - start_time) * 1000.0
            return FaceVerificationResult(
                identity_passed=False,
                liveness_passed=False,
                best_similarity=best_similarity,
                liveness_score=None,
                reason="model_unavailable",
                timings={"decode_ms": decode_ms, "extract_ms": extract_ms, "liveness_ms": liveness_ms, "total_ms": total_ms},
                threshold=threshold,
                enforce=enforce,
                liveness_min=min_score,
                image_size=image_size,
                avg_brightness=avg_brightness,
                best_box_w=best_box_w,
            )
        _face_logger.warning("PassiveLivenessChecker unavailable in shadow mode; scoring skipped", exc_info=True)
        liveness_checker = None

    real_scores: list[float] = []
    if liveness_checker is not None:
        try:
            for item in extracted:
                score_val = await run_in_threadpool(liveness_checker.score, item["bgr"], item["face_box"])
                real_scores.append(float(score_val))
        except Exception:
            if enforce:
                _face_logger.exception("Passive liveness scoring error for user '%s'", username_clean)
                liveness_ms = (time.perf_counter() - t_live) * 1000.0
                total_ms = (time.perf_counter() - start_time) * 1000.0
                return FaceVerificationResult(
                    identity_passed=False,
                    liveness_passed=False,
                    best_similarity=best_similarity,
                    liveness_score=None,
                    reason="model_error",
                    timings={"decode_ms": decode_ms, "extract_ms": extract_ms, "liveness_ms": liveness_ms, "total_ms": total_ms},
                    threshold=threshold,
                    enforce=enforce,
                    liveness_min=min_score,
                    image_size=image_size,
                    avg_brightness=avg_brightness,
                    best_box_w=best_box_w,
                )
            _face_logger.warning("PassiveLivenessChecker failed in shadow mode; scoring skipped", exc_info=True)
            real_scores = []

    liveness_ms = (time.perf_counter() - t_live) * 1000.0
    liveness_score = float(statistics.median(real_scores)) if real_scores else None
    total_ms = (time.perf_counter() - start_time) * 1000.0

    liveness_passed = (not enforce) or (liveness_score is not None and liveness_score >= min_score)
    identity_passed = bool(best_similarity >= threshold)

    if not liveness_passed:
        reason = "liveness_failed"
    elif not identity_passed:
        reason = "identity_mismatch"
    else:
        reason = "ok"

    return FaceVerificationResult(
        identity_passed=identity_passed,
        liveness_passed=liveness_passed,
        best_similarity=best_similarity,
        liveness_score=liveness_score,
        reason=reason,
        timings={
            "decode_ms": decode_ms,
            "extract_ms": extract_ms,
            "liveness_ms": liveness_ms,
            "total_ms": total_ms,
        },
        real_scores=real_scores,
        threshold=threshold,
        enforce=enforce,
        liveness_min=min_score,
        image_size=image_size,
        avg_brightness=avg_brightness,
        best_box_w=best_box_w,
    )
