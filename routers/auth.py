import os
import io
import re
import math
import base64
import hashlib
import logging
import secrets
import time
import datetime
from typing import Optional
from PIL import Image, ImageStat
import utils
from fastapi import APIRouter, HTTPException, Depends
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from database import get_db_session
from models import UserTable, TransactionTable
from assistant import chat_histories, client
from google.genai import types
from inference import (
    SFACE_MODEL_VERSION,
    NoFaceDetectedError,
    cosine_similarity_from_embeddings,
)
from utils import (
    FACE_MAX_FAILURES,
    check_answer_with_lockout,
    check_mpin_with_lockout,
    check_passphrase_similarity,
    create_access_token,
    get_current_user,
    hash_credential,
    is_face_locked,
    is_valid_display_name,
    register_face_failure,
    reset_face_failures,
    verify_credential,
)
from schemas import (
    LoginRequest,
    RegisterRequest,
    VoiceLoginRequest,
    ResetPasswordRequest,
    ResetVoiceRequest,
    FaceChallengeRequest,
    FaceLoginRequest,
    ResetFaceRequest
)

router = APIRouter()

# In-memory rate limiter for voice login attempts: username -> list of timestamp floats
voice_login_attempts = {}

DEFAULT_SECURITY_QUESTIONS = (
    "What is your favorite pet's name?",
    "In which city were you born?",
    "What is your favorite book?",
    "What was the name of your first school?",
    "What is your mother's maiden name?",
)
_LEGACY_SECURITY_QUESTIONS = {
    "alice": DEFAULT_SECURITY_QUESTIONS[0],
    "bob": DEFAULT_SECURITY_QUESTIONS[1],
    "charlie": DEFAULT_SECURITY_QUESTIONS[2],
    "david": DEFAULT_SECURITY_QUESTIONS[3],
    "emma": DEFAULT_SECURITY_QUESTIONS[4],
}
_DUMMY_ANSWER_HASH = hash_credential("__dummy_security_answer__")
_RESET_ERROR_DETAIL = "Incorrect username or security answer."


def _deterministic_fallback_question(username: str) -> str:
    digest = hashlib.sha256(username.encode("utf-8")).hexdigest()
    idx = int(digest[:8], 16) % len(DEFAULT_SECURITY_QUESTIONS)
    return DEFAULT_SECURITY_QUESTIONS[idx]


def _persist_migrated_credential(session: Session, user: UserTable, field: str, hashed: str) -> None:
    setattr(user, field, hashed)
    session.add(user)
    session.commit()


def _verify_answer_and_mpin(session: Session, user: UserTable, security_answer: str, mpin: str) -> None:
    check_answer_with_lockout(
        session,
        user,
        security_answer,
        on_success_callback=lambda h: _persist_migrated_credential(session, user, "security_answer", h),
    )
    check_mpin_with_lockout(
        session,
        user,
        mpin,
        on_success_callback=lambda h: _persist_migrated_credential(session, user, "mpin", h),
    )


@router.post("/api/login")
async def login_endpoint(request: LoginRequest, session: Session = Depends(get_db_session)):
    username = request.username.lower().strip()
    user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    
    from utils import verify_credential
    def save_pwd_hash(hashed):
        user.password = hashed
        session.add(user)
        session.commit()
        
    if user and verify_credential(request.password, user.password, on_success_callback=save_pwd_hash):
        chat_histories[username] = []
        from utils import create_access_token
        token = create_access_token(username)
        return {
            "success": True,
            "token": token,
            "username": username,
            "name": user.name
        }
    raise HTTPException(status_code=401, detail="Invalid username or password.")

@router.post("/api/register")
async def register_endpoint(request: RegisterRequest, session: Session = Depends(get_db_session)):
    username = request.username.lower().strip()
    if not username:
        raise HTTPException(status_code=400, detail="Username cannot be empty.")
    if "<" in username or ">" in username:
        raise HTTPException(status_code=400, detail="Username cannot contain '<' or '>' characters.")

    if not request.name or not request.name.strip():
        raise HTTPException(status_code=400, detail="Name cannot be empty.")
    if "<" in request.name or ">" in request.name:
        raise HTTPException(status_code=400, detail="Name cannot contain '<' or '>' characters.")
    if not is_valid_display_name(request.name):
        raise HTTPException(
            status_code=400,
            detail="Name may only contain letters, spaces, dots, apostrophes, and hyphens.",
        )
    
    # Validate MPIN is exactly 4 digits
    if not request.mpin or not re.match(r"^\d{4}$", request.mpin):
        raise HTTPException(status_code=400, detail="MPIN must be exactly a 4-digit number.")
        
    if not request.security_question or not request.security_question.strip():
        raise HTTPException(status_code=400, detail="Security question is required.")
        
    if not request.security_answer or not request.security_answer.strip():
        raise HTTPException(status_code=400, detail="Security answer is required.")
    
    user_exists = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if user_exists:
        raise HTTPException(status_code=400, detail="Username already exists.")

    face_embedding = None
    face_model_version = None
    if request.face_image_base64:
        face_embedding, face_model_version = await _compute_face_embedding_for_enrollment(request.face_image_base64)
        
    from utils import hash_credential
    try:
        new_user = UserTable(
            username=username,
            password=hash_credential(request.password),
            name=request.name,
            voice_passphrase=request.voice_passphrase,
            mpin=hash_credential(request.mpin),
            savings_balance=request.initial_savings,
            checking_balance=request.initial_checking,
            security_question=request.security_question.strip(),
            security_answer=hash_credential(request.security_answer.strip()),
            face_image=None,
            face_embedding=face_embedding,
            face_model_version=face_model_version,
        )

        
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        tx_savings = TransactionTable(
            username=username,
            date=now_str,
            type="Credit",
            amount=request.initial_savings,
            description="Initial Savings Deposit",
            category="Income"
        )
        tx_checking = TransactionTable(
            username=username,
            date=now_str,
            type="Credit",
            amount=request.initial_checking,
            description="Initial Checking Deposit",
            category="Income"
        )
        session.add(new_user)
        session.flush()
        session.add_all([tx_savings, tx_checking])
        session.commit()
        
        # Save voice print if provided
        if request.voice_audio_base64:
            os.makedirs("voices", exist_ok=True)
            ext = "webm"
            if request.voice_audio_mime:
                if "wav" in request.voice_audio_mime:
                    ext = "wav"
                elif "ogg" in request.voice_audio_mime:
                    ext = "ogg"
                elif "mp4" in request.voice_audio_mime:
                    ext = "mp4"
            filepath = f"voices/{username}_enroll.{ext}"
            audio_bytes = base64.b64decode(request.voice_audio_base64)
            with open(filepath, "wb") as f:
                f.write(audio_bytes)
        
        token = create_access_token(username)
        return {
            "success": True,
            "token": token,
            "username": username,
            "name": request.name
        }
    except IntegrityError:
        session.rollback()
        raise HTTPException(status_code=400, detail="Username already exists.")
    except Exception:
        session.rollback()
        logging.exception("Unexpected database error during registration for username '%s'", username)
        raise HTTPException(status_code=500, detail="Registration failed. Please try again.")

@router.post("/api/voice-login")
async def voice_login_endpoint(request: VoiceLoginRequest, session: Session = Depends(get_db_session)):
    spoken = request.passphrase.lower().strip()
    
    if not request.username or not request.username.strip():
        return {
            "success": False,
            "message": "Please enter your username to log in with voice."
        }
        
    username_clean = request.username.lower().strip()
    now_ts = datetime.datetime.now().timestamp()
    
    # Rate limit check: max 5 failed attempts per 5-minute rolling window
    recent_attempts = [t for t in voice_login_attempts.get(username_clean, []) if now_ts - t < 300]
    voice_login_attempts[username_clean] = recent_attempts
    if len(recent_attempts) >= 5:
        return {
            "success": False,
            "message": "Too many failed voice login attempts. Please wait 5 minutes before trying again."
        }
        
    # Minimum spoken length validation
    if len(spoken) < 6:
        voice_login_attempts[username_clean].append(now_ts)
        return {
            "success": False,
            "message": "Spoken passphrase is too short. Please speak your full registered passphrase."
        }
        
    user = session.exec(select(UserTable).where(UserTable.username == username_clean)).first()
    if not user:
        voice_login_attempts[username_clean].append(now_ts)
        return {
            "success": False,
            "message": "User not found."
        }
        
    if not user.voice_passphrase or not check_passphrase_similarity(user.voice_passphrase, spoken):
        voice_login_attempts[username_clean].append(now_ts)
        return {
            "success": False,
            "message": "Voice passphrase not matched."
        }
        
    # Clear rate limit attempts upon successful verification
    voice_login_attempts.pop(username_clean, None)
    matched_user = user
    username = matched_user.username
    
    # Bypassing voice biometric verification as requested.
    # We rely on passphrase similarity match alone.
    print(f"Bypassing voice biometric verification for '{username}' (passphrase matched).", flush=True)
        
    chat_histories[username] = []
    from utils import create_access_token
    token = create_access_token(username)
    return {
        "success": True,
        "token": token,
        "username": username,
        "name": matched_user.name,
        "message": "Voice verified successfully!"
    }

@router.get("/api/forgot-password/get-question")
async def get_security_question_endpoint(username: str, session: Session = Depends(get_db_session)):
    username = username.lower().strip()
    user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    question = (user.security_question or "").strip() if user else ""
    if not question and user:
        question = _LEGACY_SECURITY_QUESTIONS.get(username, "")
    if not question:
        question = _deterministic_fallback_question(username)
    return {"success": True, "question": question}


@router.post("/api/forgot-password/reset")
async def reset_password_endpoint(request: ResetPasswordRequest, session: Session = Depends(get_db_session)):
    username = request.username.lower().strip()
    user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if not user:
        verify_credential(request.security_answer, _DUMMY_ANSWER_HASH)
        raise HTTPException(status_code=400, detail=_RESET_ERROR_DETAIL)

    check_answer_with_lockout(
        session,
        user,
        request.security_answer,
        on_success_callback=lambda h: _persist_migrated_credential(session, user, "security_answer", h),
    )

    if not request.new_password or len(request.new_password.strip()) < 8:
        raise HTTPException(status_code=400, detail="New password must be at least 8 characters long.")

    user.password = hash_credential(request.new_password)
    session.add(user)
    session.commit()

    return {"success": True, "message": "Password reset successfully."}


@router.post("/api/settings/reset-voice")
async def reset_voice_endpoint(
    request: ResetVoiceRequest, 
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user)
):
    username = request.username.lower().strip()
    if username != current_user:
        raise HTTPException(status_code=403, detail="Forbidden: You cannot modify other users' settings.")
        
    user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
        
    _verify_answer_and_mpin(session, user, request.security_answer, request.mpin)
        
    user.voice_passphrase = request.new_voice_phrase.strip()
    session.add(user)
    session.commit()
    
    # Save new voice print if provided
    if request.voice_audio_base64:
        os.makedirs("voices", exist_ok=True)
        ext = "webm"
        if request.voice_audio_mime:
            if "wav" in request.voice_audio_mime:
                ext = "wav"
            elif "ogg" in request.voice_audio_mime:
                ext = "ogg"
            elif "mp4" in request.voice_audio_mime:
                ext = "mp4"
        filepath = f"voices/{username}_enroll.{ext}"
        audio_bytes = base64.b64decode(request.voice_audio_base64)
        with open(filepath, "wb") as f:
            f.write(audio_bytes)
            
    return {"success": True, "message": "Voice phrase reset successfully."}

face_analyzer = None
_face_logger = logging.getLogger("bankvoiceai.face")

# Face capture & liveness policy constants
MIN_IMAGE_BRIGHTNESS = 40.0
FACE_CHALLENGE_TTL_SECONDS = 60
FACE_CHALLENGE_INTERVAL_MS = 400
FACE_CHALLENGE_NEUTRAL_MS = 1200
FACE_CHALLENGE_STEP_MS = 2400
FACE_CHALLENGE_SEQUENCES = (("left",), ("right",), ("left", "right"), ("right", "left"))
LIVENESS_MIN_FACE_FRAMES = 6
LIVENESS_NEUTRAL_YAW = 0.10
LIVENESS_TURN_YAW = 0.35
LIVENESS_TURN_CONSECUTIVE_FRAMES = 2
LIVENESS_SAME_FACE_MIN = 0.30
# +1: captured webcam frames are un-mirrored; turning to the user's LEFT shifts nose toward +x (positive yaw).
YAW_SIGN = 1

face_challenges: dict[str, dict] = {}


def get_face_analyzer():
    global face_analyzer
    if face_analyzer is None:
        from inference import SFaceAnalysis
        face_analyzer = SFaceAnalysis()
    return face_analyzer


def _decode_base64_image(raw_b64: str) -> Image.Image:
    if not raw_b64 or not isinstance(raw_b64, str):
        raise ValueError("Empty image payload")
    payload = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
    if not payload.strip():
        raise ValueError("Empty image payload")
    img_bytes = base64.b64decode(payload, validate=True)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def _compute_image_brightness(img: Image.Image) -> float:
    stat = ImageStat.Stat(img.convert("L"))
    return float(stat.mean[0])


def _ensure_image_brightness(img: Image.Image) -> float:
    brightness = _compute_image_brightness(img)
    if brightness < MIN_IMAGE_BRIGHTNESS:
        raise HTTPException(
            status_code=400,
            detail="Image too dark. Please add light and try again.",
        )
    return brightness


async def _compute_face_embedding_for_enrollment(face_image_base64: str) -> tuple[list[float], str]:
    try:
        img = _decode_base64_image(face_image_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image.")

    _ensure_image_brightness(img)

    try:
        analyzer = await run_in_threadpool(get_face_analyzer)
    except Exception:
        _face_logger.exception("Failed to load SFaceAnalysis model during enrollment")
        raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")

    try:
        embedding = await run_in_threadpool(analyzer.embed, img)
        return embedding, SFACE_MODEL_VERSION
    except NoFaceDetectedError:
        raise HTTPException(status_code=400, detail="No face found in the photo. Please retake it.")
    except Exception:
        _face_logger.exception("Face embedding error during enrollment")
        raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")


def _raise_face_locked(secs_remaining: int) -> None:
    mins_remaining = max(1, math.ceil(secs_remaining / 60))
    raise HTTPException(
        status_code=423,
        detail=f"Face login is temporarily locked. Try again in {mins_remaining} minutes.",
    )


def _handle_face_verification_failure(session: Session, username_clean: str) -> None:
    new_failures = register_face_failure(session, username_clean)
    if new_failures >= FACE_MAX_FAILURES:
        refreshed = session.exec(select(UserTable).where(UserTable.username == username_clean)).first()
        _, secs_remaining = is_face_locked(refreshed)
        _raise_face_locked(secs_remaining)
    raise HTTPException(status_code=401, detail="Face verification failed.")


def _purge_expired_challenges(now: float) -> None:
    expired_ids = [
        cid for cid, entry in face_challenges.items()
        if (now - entry["created_at"]) >= FACE_CHALLENGE_TTL_SECONDS
    ]
    for cid in expired_ids:
        del face_challenges[cid]


def _classify_yaw(yaw: float) -> str:
    if abs(yaw) <= LIVENESS_NEUTRAL_YAW:
        return "neutral"
    signed = YAW_SIGN * yaw
    if signed >= LIVENESS_TURN_YAW:
        return "left"
    if signed <= -LIVENESS_TURN_YAW:
        return "right"
    return "mid"


def _has_consecutive_turn_sequence(face_labels: list[str], challenge_steps: list[str]) -> bool:
    try:
        pos = face_labels.index("neutral") + 1
    except ValueError:
        return False

    run_len = LIVENESS_TURN_CONSECUTIVE_FRAMES
    for step in challenge_steps:
        matched = False
        while pos <= len(face_labels) - run_len:
            if all(face_labels[pos + offset] == step for offset in range(run_len)):
                pos += run_len
                matched = True
                break
            pos += 1
        if not matched:
            return False
    return True


def _evaluate_liveness_and_identity(
    analyzed_frames: list[dict],
    frame_labels: list[str],
    challenge_steps: list[str],
    stored_embedding: list[float],
    threshold: float,
) -> tuple[bool, str, Optional[float], Optional[float], Optional[int]]:
    if len(analyzed_frames) < LIVENESS_MIN_FACE_FRAMES:
        return False, "too_few_faces", None, None, None

    face_labels = [lbl for lbl in frame_labels if lbl != "no_face"]
    seq_ok = _has_consecutive_turn_sequence(face_labels, challenge_steps)

    neutral_frames = [
        frame for frame, lbl in zip(analyzed_frames, face_labels)
        if lbl == "neutral"
    ]
    if not neutral_frames:
        return False, "liveness_failed", None, None, None

    best_neutral = max(
        neutral_frames,
        key=lambda f: cosine_similarity_from_embeddings(stored_embedding, f["embedding"]),
    )
    best_neutral_sim = cosine_similarity_from_embeddings(stored_embedding, best_neutral["embedding"])
    best_box_w = best_neutral.get("face_box_w")

    min_consistency_sim = min(
        cosine_similarity_from_embeddings(best_neutral["embedding"], f["embedding"])
        for f in analyzed_frames
    )
    consistency_ok = min_consistency_sim >= LIVENESS_SAME_FACE_MIN
    identity_ok = best_neutral_sim >= threshold

    if not seq_ok:
        return False, "liveness_failed", best_neutral_sim, min_consistency_sim, best_box_w
    if not consistency_ok:
        return False, "consistency_failed", best_neutral_sim, min_consistency_sim, best_box_w
    if not identity_ok:
        return False, "identity_mismatch", best_neutral_sim, min_consistency_sim, best_box_w
    return True, "pass", best_neutral_sim, min_consistency_sim, best_box_w


@router.post("/api/face-challenge")
async def face_challenge_endpoint(request: FaceChallengeRequest):
    now = time.monotonic()
    _purge_expired_challenges(now)
    username_clean = request.username.lower().strip()
    for existing_id in [cid for cid, entry in face_challenges.items() if entry["username"] == username_clean]:
        del face_challenges[existing_id]

    steps = list(secrets.choice(FACE_CHALLENGE_SEQUENCES))
    neutral_frames = FACE_CHALLENGE_NEUTRAL_MS // FACE_CHALLENGE_INTERVAL_MS
    step_frames = FACE_CHALLENGE_STEP_MS // FACE_CHALLENGE_INTERVAL_MS
    phases = [{"type": "neutral", "duration_ms": FACE_CHALLENGE_NEUTRAL_MS, "frames": neutral_frames}]
    for step in steps:
        phases.append({"type": step, "duration_ms": FACE_CHALLENGE_STEP_MS, "frames": step_frames})
    total_frames = neutral_frames + step_frames * len(steps)

    challenge_id = secrets.token_urlsafe(16)
    face_challenges[challenge_id] = {
        "username": username_clean,
        "steps": steps,
        "created_at": now,
        "used": False,
    }
    return {
        "challenge_id": challenge_id,
        "steps": steps,
        "expires_in": FACE_CHALLENGE_TTL_SECONDS,
        "frames": total_frames,
        "interval_ms": FACE_CHALLENGE_INTERVAL_MS,
        "neutral_ms": FACE_CHALLENGE_NEUTRAL_MS,
        "step_ms": FACE_CHALLENGE_STEP_MS,
        "phases": phases,
    }


@router.post("/api/face-login")
async def face_login_endpoint(request: FaceLoginRequest, session: Session = Depends(get_db_session)):
    now = time.monotonic()
    _purge_expired_challenges(now)

    username_clean = request.username.lower().strip()
    if not username_clean:
        raise HTTPException(status_code=401, detail="Face verification failed.")

    challenge = face_challenges.get(request.challenge_id)
    if challenge is None or challenge["used"] or challenge["username"] != username_clean:
        _face_logger.warning("Face login failed: invalid or replayed challenge for '%s'", username_clean)
        raise HTTPException(status_code=401, detail="Face verification failed.")

    user = session.exec(select(UserTable).where(UserTable.username == username_clean)).first()
    if not user:
        _face_logger.warning("Face login failed: unknown username '%s'", username_clean)
        raise HTTPException(status_code=401, detail="Face verification failed.")

    locked, secs_remaining = is_face_locked(user)
    if locked:
        _raise_face_locked(secs_remaining)

    if user.face_embedding is None or user.face_model_version != SFACE_MODEL_VERSION:
        _face_logger.warning("no current face embedding for '%s' (needs re-enrolment)", username_clean)
        raise HTTPException(status_code=401, detail="Face verification failed.")

    # Mark challenge used before decoding/analyzing frames so it can never be replayed
    challenge["used"] = True
    challenge_steps = list(challenge["steps"])

    try:
        decoded_frames = [_decode_base64_image(raw_frame) for raw_frame in request.frames]
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image.")

    brightnesses = [_compute_image_brightness(img) for img in decoded_frames]
    dark_count = sum(1 for b in brightnesses if b < MIN_IMAGE_BRIGHTNESS)
    if dark_count > len(decoded_frames) / 2:
        raise HTTPException(status_code=400, detail="Image too dark. Please add light and try again.")

    try:
        analyzer = await run_in_threadpool(get_face_analyzer)
    except Exception:
        _face_logger.exception("Error loading local SFaceAnalysis model")
        raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")

    analyzed_frames: list[dict] = []
    yaw_strs: list[str] = []
    frame_labels: list[str] = []
    try:
        for img in decoded_frames:
            try:
                frame_info = await run_in_threadpool(analyzer.analyze_frame, img)
                analyzed_frames.append(frame_info)
                yaw_val = float(frame_info["yaw"])
                yaw_strs.append(f"{yaw_val:.2f}")
                frame_labels.append(_classify_yaw(yaw_val))
            except NoFaceDetectedError:
                yaw_strs.append("none")
                frame_labels.append("no_face")
    except Exception:
        _face_logger.exception("Local face liveness error for user '%s'", username_clean)
        raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")

    threshold = utils.FACE_MATCH_THRESHOLD
    passed, outcome_reason, best_neutral_sim, min_consistency_sim, best_box_w = _evaluate_liveness_and_identity(
        analyzed_frames=analyzed_frames,
        frame_labels=frame_labels,
        challenge_steps=challenge_steps,
        stored_embedding=user.face_embedding,
        threshold=threshold,
    )

    sample_img = decoded_frames[0]
    avg_brightness = sum(brightnesses) / len(brightnesses)
    _face_logger.info(
        "1:1 face liveness for '%s': steps=%s yaws=[%s] labels=[%s] "
        "best_neutral_sim=%s threshold=%.4g min_consistency_sim=%s face_box_w=%s size=%dx%d brightness=%.1f outcome=%s",
        username_clean,
        challenge_steps,
        ",".join(yaw_strs),
        ",".join(frame_labels),
        f"{best_neutral_sim:.4f}" if best_neutral_sim is not None else "n/a",
        threshold,
        f"{min_consistency_sim:.4f}" if min_consistency_sim is not None else "n/a",
        best_box_w if best_box_w is not None else "n/a",
        sample_img.width,
        sample_img.height,
        avg_brightness,
        outcome_reason,
    )

    if passed:
        reset_face_failures(session, username_clean)
        chat_histories[username_clean] = []
        token = create_access_token(username_clean)
        return {
            "success": True,
            "token": token,
            "username": username_clean,
            "name": user.name,
            "message": "Face verified successfully!"
        }

    _handle_face_verification_failure(session, username_clean)


@router.post("/api/settings/reset-face")
async def reset_face_endpoint(
    request: ResetFaceRequest, 
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user)
):
    username = request.username.lower().strip()
    if username != current_user:
        raise HTTPException(status_code=403, detail="Forbidden: You cannot modify other users' settings.")
        
    user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")
        
    _verify_answer_and_mpin(session, user, request.security_answer, request.mpin)
    face_embedding, face_model_version = await _compute_face_embedding_for_enrollment(request.face_image_base64)
        
    user.face_embedding = face_embedding
    user.face_model_version = face_model_version
    user.face_image = None
    user.failed_face_attempts = 0
    user.face_locked_until = None
    session.add(user)
    session.commit()
    
    return {"success": True, "message": "Face scan enrolled successfully."}


