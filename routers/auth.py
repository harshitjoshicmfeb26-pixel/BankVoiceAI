import hashlib
import logging
import math
from typing import Optional
import datetime
import utils
from fastapi import APIRouter, HTTPException, Depends, Header, Request
from fastapi.concurrency import run_in_threadpool
from PIL import Image
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from audit import record_audit_event
from database import get_db_session
import face_verification
from face_verification import (
    MIN_FACE_BOX_WIDTH,
    MIN_IMAGE_BRIGHTNESS,
    compute_image_brightness as _compute_image_brightness,
    decode_base64_image as _decode_base64_image,
    extract_face_with_box as _extract_face_with_box,
)
from models import UserTable, TransactionTable
from password_policy import PasswordPolicyError, validate_mpin, validate_password
from rate_limit import (
    FACE_LOGIN_RATE_LIMIT_MAX,
    FACE_LOGIN_RATE_LIMIT_WINDOW_SECONDS,
    IP_AUTH_RATE_LIMIT_MAX,
    IP_AUTH_RATE_LIMIT_WINDOW_SECONDS,
    IP_FORGOT_PASSWORD_RATE_LIMIT_MAX,
    IP_FORGOT_PASSWORD_RATE_LIMIT_WINDOW_SECONDS,
    IP_REGISTER_RATE_LIMIT_MAX,
    IP_REGISTER_RATE_LIMIT_WINDOW_SECONDS,
    LOGIN_RATE_LIMIT_MAX,
    LOGIN_RATE_LIMIT_WINDOW_SECONDS,
    enforce_ip_rate_limit,
    enforce_rate_limit,
)
from state_store import get_state_store
from translations import get_translated_message
from inference import (
    SFACE_MODEL_VERSION,
    NoFaceDetectedError,
)
from utils import (
    FACE_MAX_FAILURES,
    check_answer_with_lockout,
    check_mpin_with_lockout,
    create_access_token,
    extract_token_revocation_info,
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
    ResetPasswordRequest,
    FaceLoginRequest,
    ResetFaceRequest,
)

router = APIRouter()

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
_DUMMY_PASSWORD_HASH = hash_credential("__dummy_password__", kind="password")
_DUMMY_ANSWER_HASH = hash_credential("__dummy_security_answer__", kind="answer")
_logger = logging.getLogger("bankvoiceai.auth")


def _deterministic_fallback_question(username: str) -> str:
    digest = hashlib.sha256(username.encode("utf-8")).hexdigest()
    idx = int(digest[:8], 16) % len(DEFAULT_SECURITY_QUESTIONS)
    return DEFAULT_SECURITY_QUESTIONS[idx]


def _persist_migrated_credential(session: Session, user: UserTable, field: str, hashed: str) -> None:
    setattr(user, field, hashed)
    session.add(user)
    session.commit()


def _verify_answer_and_mpin(
    session: Session,
    user: UserTable,
    security_answer: str,
    mpin: str,
    *,
    answer_mismatch_detail: str = "Incorrect username or security answer.",
) -> None:
    check_answer_with_lockout(
        session,
        user,
        security_answer,
        on_success_callback=lambda h: _persist_migrated_credential(session, user, "security_answer", h),
        mismatch_detail=answer_mismatch_detail,
    )
    check_mpin_with_lockout(
        session,
        user,
        mpin,
        on_success_callback=lambda h: _persist_migrated_credential(session, user, "mpin", h),
    )


@router.post("/api/login")
async def login_endpoint(
    request: LoginRequest,
    http_request: Request,
    session: Session = Depends(get_db_session),
):
    username = request.username.lower().strip()
    auth_lang = request.language or "en-in"
    enforce_ip_rate_limit(
        bucket="ip_auth",
        limit=IP_AUTH_RATE_LIMIT_MAX,
        window_seconds=IP_AUTH_RATE_LIMIT_WINDOW_SECONDS,
        endpoint="/api/login",
        username=username,
        channel="web",
        request=http_request,
    )
    enforce_rate_limit(
        bucket="login",
        username=username,
        limit=LOGIN_RATE_LIMIT_MAX,
        window_seconds=LOGIN_RATE_LIMIT_WINDOW_SECONDS,
        endpoint="/api/login",
        channel="web",
        request=http_request,
    )
    user = session.exec(select(UserTable).where(UserTable.username == username)).first() if username else None

    def save_pwd_hash(hashed):
        user.password = hashed
        session.add(user)
        session.commit()

    if user and verify_credential(
        request.password,
        user.password,
        kind="password",
        on_success_callback=save_pwd_hash,
    ):
        get_state_store().clear_chat_history(username)
        token = create_access_token(username)
        record_audit_event(
            "login_success",
            username=username,
            channel="web",
            request=http_request,
            details={"method": "password"},
        )
        return {
            "success": True,
            "token": token,
            "username": username,
            "name": user.name,
        }

    if not user:
        # Constant-ish Argon2id work on unknown usernames so timing does not leak existence
        verify_credential(request.password, _DUMMY_PASSWORD_HASH, kind="password")
        _logger.warning("Password login failed: unknown username '%s'", username or "<empty>")
        failure_reason = "missing_username" if not username else "unknown_user"
    else:
        _logger.warning("Password login failed: invalid credentials for '%s'", username)
        failure_reason = "invalid_credentials"

    record_audit_event(
        "login_failed",
        username=username or None,
        channel="web",
        request=http_request,
        details={"method": "password", "reason": failure_reason},
    )
    raise HTTPException(status_code=401, detail=get_translated_message("login_failed", auth_lang))


@router.post("/api/logout")
async def logout_endpoint(
    http_request: Request,
    authorization: Optional[str] = Header(None),
    current_user: str = Depends(get_current_user),
):
    jti, remaining_ttl = extract_token_revocation_info(authorization)
    if jti:
        get_state_store().revoke(jti, remaining_ttl)
    record_audit_event(
        "logout",
        username=current_user,
        channel="web",
        request=http_request,
        details={},
    )
    return {"success": True}

@router.post("/api/register")
async def register_endpoint(
    request: RegisterRequest,
    http_request: Request,
    session: Session = Depends(get_db_session),
):
    username = request.username.lower().strip()
    enforce_ip_rate_limit(
        bucket="ip_register",
        limit=IP_REGISTER_RATE_LIMIT_MAX,
        window_seconds=IP_REGISTER_RATE_LIMIT_WINDOW_SECONDS,
        endpoint="/api/register",
        username=username,
        channel="web",
        request=http_request,
    )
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
    
    # Validate password & MPIN policy (NIST-style checks; never log rejected values)
    auth_lang = request.language or "en-in"
    try:
        validated_password = validate_password(
            request.password,
            username=username,
            display_name=request.name,
            language=auth_lang,
        )
        validated_mpin = validate_mpin(
            request.mpin,
            language=auth_lang,
        )
    except PasswordPolicyError as exc:
        raise HTTPException(status_code=400, detail=exc.message)
        
    if not request.security_question or not request.security_question.strip():
        raise HTTPException(status_code=400, detail="Security question is required.")
        
    if not request.security_answer or not request.security_answer.strip():
        raise HTTPException(status_code=400, detail="Security answer is required.")
    
    # Public registration necessarily tells a claimant when a chosen username is taken;
    # this is acceptable because account enumeration on auth routes is blocked (uniform
    # errors on login, face-login, forgot-password, and settings) and /api/register is
    # additionally throttled by a strict per-IP hourly rate limit.
    user_exists = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if user_exists:
        raise HTTPException(status_code=400, detail="Username already exists.")

    from money import to_paise
    try:
        initial_savings_paise = to_paise(request.initial_savings, allow_zero=True)
        initial_checking_paise = to_paise(request.initial_checking, allow_zero=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid initial balance: {exc}")

    face_embedding = None
    face_model_version = None
    if request.face_image_base64:
        face_embedding, face_model_version = await _compute_face_embedding_for_enrollment(request.face_image_base64)
        
    try:
        new_user = UserTable(
            username=username,
            password=hash_credential(validated_password, kind="password"),
            name=request.name,
            mpin=hash_credential(validated_mpin, kind="mpin"),
            savings_balance_paise=initial_savings_paise,
            checking_balance_paise=initial_checking_paise,
            security_question=request.security_question.strip(),
            security_answer=hash_credential(request.security_answer.strip(), kind="answer"),
            face_image=None,
            face_embedding=face_embedding,
            face_model_version=face_model_version,
        )

        
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        opening_txs = []
        if initial_savings_paise > 0:
            opening_txs.append(
                TransactionTable(
                    username=username,
                    date=now_str,
                    type="Credit",
                    amount_paise=initial_savings_paise,
                    description="Initial Savings Deposit",
                    category="Income",
                )
            )
        if initial_checking_paise > 0:
            opening_txs.append(
                TransactionTable(
                    username=username,
                    date=now_str,
                    type="Credit",
                    amount_paise=initial_checking_paise,
                    description="Initial Checking Deposit",
                    category="Income",
                )
            )
        session.add(new_user)
        session.flush()
        if opening_txs:
            session.add_all(opening_txs)
        session.commit()
        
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
async def reset_password_endpoint(
    request: ResetPasswordRequest,
    http_request: Request,
    session: Session = Depends(get_db_session),
):
    username = request.username.lower().strip()
    auth_lang = request.language or "en-in"
    enforce_ip_rate_limit(
        bucket="ip_forgot_password",
        limit=IP_FORGOT_PASSWORD_RATE_LIMIT_MAX,
        window_seconds=IP_FORGOT_PASSWORD_RATE_LIMIT_WINDOW_SECONDS,
        endpoint="/api/forgot-password/reset",
        username=username,
        channel="web",
        request=http_request,
    )
    mismatch_detail = get_translated_message("reset_verification_failed", auth_lang)
    user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if not user:
        verify_credential(request.security_answer, _DUMMY_ANSWER_HASH, kind="answer")
        _logger.warning("Password reset verification failed: unknown username '%s'", username or "<empty>")
        raise HTTPException(status_code=400, detail=mismatch_detail)

    check_answer_with_lockout(
        session,
        user,
        request.security_answer,
        on_success_callback=lambda h: _persist_migrated_credential(session, user, "security_answer", h),
        mismatch_detail=mismatch_detail,
    )

    try:
        validated_new_password = validate_password(
            request.new_password,
            username=username,
            display_name=user.name,
            language=auth_lang,
        )
    except PasswordPolicyError as exc:
        raise HTTPException(status_code=400, detail=exc.message)

    user.password = hash_credential(validated_new_password, kind="password")
    session.add(user)
    session.commit()

    record_audit_event(
        "password_reset",
        username=username,
        channel="web",
        request=http_request,
        details={},
    )
    return {"success": True, "message": "Password reset successfully."}

face_analyzer = None
passive_liveness_checker = None
_face_logger = logging.getLogger("bankvoiceai.face")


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


def _handle_face_verification_failure(
    session: Session,
    username_clean: str,
    *,
    fail_detail: str = "Face verification failed.",
) -> None:
    new_failures = register_face_failure(session, username_clean)
    if new_failures >= FACE_MAX_FAILURES:
        refreshed = session.exec(select(UserTable).where(UserTable.username == username_clean)).first()
        _, secs_remaining = is_face_locked(refreshed)
        _raise_face_locked(secs_remaining)
    raise HTTPException(status_code=401, detail=fail_detail)


@router.post("/api/face-login")
async def face_login_endpoint(
    request: FaceLoginRequest,
    http_request: Request,
    session: Session = Depends(get_db_session),
):
    username_clean = request.username.lower().strip()
    auth_lang = request.language or "en-in"
    face_fail_detail = get_translated_message("face_verification_failed", auth_lang)

    enforce_ip_rate_limit(
        bucket="ip_auth",
        limit=IP_AUTH_RATE_LIMIT_MAX,
        window_seconds=IP_AUTH_RATE_LIMIT_WINDOW_SECONDS,
        endpoint="/api/face-login",
        username=username_clean,
        channel="face",
        request=http_request,
    )
    enforce_rate_limit(
        bucket="face_login",
        username=username_clean,
        limit=FACE_LOGIN_RATE_LIMIT_MAX,
        window_seconds=FACE_LOGIN_RATE_LIMIT_WINDOW_SECONDS,
        endpoint="/api/face-login",
        channel="face",
        request=http_request,
    )

    def _audit_face_fail(reason: str) -> None:
        record_audit_event(
            "login_failed",
            username=username_clean or None,
            channel="face",
            request=http_request,
            details={"method": "face", "reason": reason},
        )

    if not username_clean:
        _audit_face_fail("missing_username")
        raise HTTPException(status_code=401, detail=face_fail_detail)

    user = session.exec(select(UserTable).where(UserTable.username == username_clean)).first()
    if not user:
        _face_logger.warning("Face login failed: unknown username '%s'", username_clean)
        _audit_face_fail("unknown_user")
        raise HTTPException(status_code=401, detail=face_fail_detail)

    locked, secs_remaining = is_face_locked(user)
    if locked:
        _audit_face_fail("locked")
        _raise_face_locked(secs_remaining)

    res = await face_verification.verify_face_frames(
        session,
        user,
        request.frames,
        analyzer_getter=get_face_analyzer,
        liveness_getter=get_passive_liveness_checker,
    )

    if res.reason == "invalid_image":
        _audit_face_fail("invalid_image")
        raise HTTPException(status_code=400, detail="Invalid image.")
    if res.reason == "too_dark":
        _audit_face_fail("too_dark")
        raise HTTPException(status_code=400, detail="Image too dark. Please add light and try again.")
    if res.reason == "no_current_embedding":
        _face_logger.warning("no current face embedding for '%s' (needs re-enrolment)", username_clean)
        _audit_face_fail("no_current_embedding")
        raise HTTPException(status_code=401, detail=face_fail_detail)
    if res.reason in {"model_unavailable", "model_error"}:
        _audit_face_fail("model_unavailable")
        raise HTTPException(status_code=503, detail="Face login is temporarily unavailable.")
    if res.reason == "no_face_detected":
        _face_logger.info("No face detected in any live frame for user '%s'", username_clean)
        _audit_face_fail("no_face_detected")
        _handle_face_verification_failure(session, username_clean, fail_detail=face_fail_detail)
    if res.reason == "face_too_small":
        w_px = res.image_size[0] if res.image_size else 0
        h_px = res.image_size[1] if res.image_size else 0
        _face_logger.info(
            "Face login rejected (face too small) for '%s': face_box_w=%d min=%d size=%dx%d",
            username_clean,
            res.best_box_w or 0,
            MIN_FACE_BOX_WIDTH,
            w_px,
            h_px,
        )
        _audit_face_fail("face_too_small")
        raise HTTPException(status_code=400, detail="Please move closer to the camera.")

    w_px, h_px = res.image_size or (0, 0)
    _face_logger.info(
        "1:1 face login for '%s': real_scores=[%s] liveness_score=%s "
        "best_similarity=%.4f threshold=%.4g enforce=%s liveness_min=%.4g "
        "size=%dx%d brightness=%.1f face_box_w=%s elapsed_ms=%.1f",
        username_clean,
        ",".join(f"{s:.3f}" for s in res.real_scores),
        f"{res.liveness_score:.3f}" if res.liveness_score is not None else "n/a",
        res.best_similarity or 0.0,
        res.threshold,
        "on" if res.enforce else "off",
        res.liveness_min,
        w_px,
        h_px,
        res.avg_brightness or 0.0,
        res.best_box_w,
        res.timings.get("total_ms", 0.0),
    )

    if not res.liveness_passed:
        _audit_face_fail("liveness_failed")
        raise HTTPException(
            status_code=401,
            detail="Face not verified. Please look directly at the camera.",
        )

    if res.identity_passed:
        reset_face_failures(session, username_clean)
        get_state_store().clear_chat_history(username_clean)
        token = create_access_token(username_clean)
        record_audit_event(
            "login_success",
            username=username_clean,
            channel="face",
            request=http_request,
            details={"method": "face"},
        )
        return {
            "success": True,
            "token": token,
            "username": username_clean,
            "name": user.name,
            "message": "Face verified successfully!"
        }

    _audit_face_fail("identity_mismatch")
    _handle_face_verification_failure(session, username_clean, fail_detail=face_fail_detail)


@router.post("/api/settings/reset-face")
async def reset_face_endpoint(
    request: ResetFaceRequest,
    http_request: Request,
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user),
):
    username = request.username.lower().strip()
    if username != current_user:
        raise HTTPException(status_code=403, detail="Forbidden: You cannot modify other users' settings.")

    user = session.exec(select(UserTable).where(UserTable.username == username)).first()
    if not user:
        _logger.warning("Reset face denied: JWT subject '%s' not found in database", username)
        raise HTTPException(status_code=403, detail="Forbidden: You cannot modify other users' settings.")

    auth_lang = request.language or "en-in"
    _verify_answer_and_mpin(
        session,
        user,
        request.security_answer,
        request.mpin,
        answer_mismatch_detail=get_translated_message("reset_verification_failed", auth_lang),
    )
    face_embedding, face_model_version = await _compute_face_embedding_for_enrollment(request.face_image_base64)
        
    user.face_embedding = face_embedding
    user.face_model_version = face_model_version
    user.face_image = None
    user.failed_face_attempts = 0
    user.face_locked_until = None
    session.add(user)
    session.commit()
    
    record_audit_event(
        "face_reset",
        username=username,
        channel="web",
        request=http_request,
        details={},
    )
    return {"success": True, "message": "Face scan enrolled successfully."}


