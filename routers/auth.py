import os
import io
import re
import math
import base64
import hashlib
import logging
import statistics
import time
import datetime
from typing import Optional
import numpy as np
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
passive_liveness_checker = None
_face_logger = logging.getLogger("bankvoiceai.face")
MIN_IMAGE_BRIGHTNESS = 40.0
MIN_FACE_BOX_WIDTH = 80


def get_face_analyzer():
    global face_analyzer
    if face_analyzer is None:
        from inference import SFaceAnalysis
        face_analyzer = SFaceAnalysis()
    return face_analyzer


def get_passive_liveness_checker():
    global passive_liveness_checker
    if passive_liveness_checker is None:
        from inference import PassiveLivenessChecker
        passive_liveness_checker = PassiveLivenessChecker()
    return passive_liveness_checker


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


def _extract_face_with_box(analyzer, img: Image.Image) -> tuple[list[float], list[float], np.ndarray]:
    """Extract normalized face embedding plus BGR image and [x, y, w, h] box for passive anti-spoofing."""
    if hasattr(analyzer, "extract_face"):
        res = analyzer.extract_face(img)
        return res["embedding"], res["face_box"], res["bgr"]

    embedding = analyzer.embed(img)
    rgb = np.asarray(img.convert("RGB"))
    bgr = rgb[:, :, ::-1].copy()
    return embedding, [0.0, 0.0, float(img.width), float(img.height)], bgr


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
        embedding, face_box, bgr = await run_in_threadpool(_extract_face_with_box, analyzer, img)
    except NoFaceDetectedError:
        raise HTTPException(status_code=400, detail="No face found in the photo. Please retake it.")
    except Exception:
        _face_logger.exception("Face embedding error during enrollment")
        raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")

    face_box_w = max(1, int(round(float(face_box[2]))))
    if face_box_w < MIN_FACE_BOX_WIDTH:
        _face_logger.info(
            "Enrollment rejected (face too small): face_box_w=%d min=%d size=%dx%d",
            face_box_w,
            MIN_FACE_BOX_WIDTH,
            img.width,
            img.height,
        )
        raise HTTPException(status_code=400, detail="Please move closer to the camera.")

    enforce = utils.PASSIVE_LIVENESS_ENFORCE
    min_score = utils.PASSIVE_LIVENESS_MIN_SCORE
    checker = None
    try:
        checker = await run_in_threadpool(get_passive_liveness_checker)
    except Exception:
        if enforce:
            _face_logger.exception("Failed to load PassiveLivenessChecker during enrollment")
            raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")
        _face_logger.warning("Passive liveness shadow check skipped during enrollment", exc_info=True)

    if checker is not None:
        try:
            real_score = float(await run_in_threadpool(checker.score, bgr, face_box))
        except Exception:
            if enforce:
                _face_logger.exception("Passive liveness scoring error during enrollment")
                raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")
            _face_logger.warning("Passive liveness shadow check skipped during enrollment", exc_info=True)
        else:
            _face_logger.info(
                "Enrollment passive liveness: real_score=%.3f size=%dx%d face_box_w=%d enforce=%s min_score=%.4g",
                real_score,
                img.width,
                img.height,
                face_box_w,
                "on" if enforce else "off",
                min_score,
            )
            if enforce and real_score < min_score:
                raise HTTPException(
                    status_code=400,
                    detail="Face scan could not be verified as live. Please retake it in good light.",
                )

    return embedding, SFACE_MODEL_VERSION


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


@router.post("/api/face-login")
async def face_login_endpoint(request: FaceLoginRequest, session: Session = Depends(get_db_session)):
    start_time = time.perf_counter()

    try:
        decoded_frames = [_decode_base64_image(raw_frame) for raw_frame in request.frames]
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image.")

    brightnesses = [_compute_image_brightness(img) for img in decoded_frames]
    dark_count = sum(1 for b in brightnesses if b < MIN_IMAGE_BRIGHTNESS)
    if dark_count > len(decoded_frames) / 2:
        raise HTTPException(status_code=400, detail="Image too dark. Please add light and try again.")

    username_clean = request.username.lower().strip()
    if not username_clean:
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

    try:
        analyzer = await run_in_threadpool(get_face_analyzer)
    except Exception:
        _face_logger.exception("Error loading local SFaceAnalysis model")
        raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")

    enforce = utils.PASSIVE_LIVENESS_ENFORCE
    min_score = utils.PASSIVE_LIVENESS_MIN_SCORE
    threshold = utils.FACE_MATCH_THRESHOLD

    extracted: list[dict] = []
    try:
        for img in decoded_frames:
            try:
                embedding, face_box, bgr = await run_in_threadpool(_extract_face_with_box, analyzer, img)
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
        raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")

    if not extracted:
        _face_logger.info("No face detected in any live frame for user '%s'", username_clean)
        _handle_face_verification_failure(session, username_clean)

    best_idx = max(range(len(extracted)), key=lambda idx: extracted[idx]["similarity"])
    best_frame = extracted[best_idx]
    best_similarity = best_frame["similarity"]
    best_box_w = best_frame["box_w"]

    if best_box_w < MIN_FACE_BOX_WIDTH:
        _face_logger.info(
            "Face login rejected (face too small) for '%s': face_box_w=%d min=%d size=%dx%d",
            username_clean,
            best_box_w,
            MIN_FACE_BOX_WIDTH,
            decoded_frames[0].width,
            decoded_frames[0].height,
        )
        raise HTTPException(status_code=400, detail="Please move closer to the camera.")

    try:
        liveness_checker = await run_in_threadpool(get_passive_liveness_checker)
    except Exception:
        if enforce:
            _face_logger.exception("Error loading PassiveLivenessChecker while enforce is on")
            raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")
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
                raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")
            _face_logger.warning("PassiveLivenessChecker failed in shadow mode; scoring skipped", exc_info=True)
            real_scores = []

    liveness_score = float(statistics.median(real_scores)) if real_scores else None
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    sample_img = decoded_frames[0]
    avg_brightness = sum(brightnesses) / len(brightnesses)

    _face_logger.info(
        "1:1 face login for '%s': real_scores=[%s] liveness_score=%s "
        "best_similarity=%.4f threshold=%.4g enforce=%s liveness_min=%.4g "
        "size=%dx%d brightness=%.1f face_box_w=%s elapsed_ms=%.1f",
        username_clean,
        ",".join(f"{s:.3f}" for s in real_scores),
        f"{liveness_score:.3f}" if liveness_score is not None else "n/a",
        best_similarity,
        threshold,
        "on" if enforce else "off",
        min_score,
        sample_img.width,
        sample_img.height,
        avg_brightness,
        best_box_w,
        elapsed_ms,
    )

    if enforce and (liveness_score is None or liveness_score < min_score):
        raise HTTPException(
            status_code=401,
            detail="Face not verified. Please look directly at the camera.",
        )

    if best_similarity >= threshold:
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


