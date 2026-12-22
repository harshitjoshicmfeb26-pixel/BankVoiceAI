import base64
import datetime
import io
import logging
import time

import jwt
import pytest
from PIL import Image
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlmodel import Session, select

import audit
import face_verification
import payment_auth
import rate_limit
import routers.chat as chat_router
from database import engine
from face_verification import FaceVerificationResult
from models import UserTable
from state_store import get_state_store
from utils import JWT_ALGORITHM, JWT_SECRET, create_access_token


def _make_dummy_frame() -> str:
    img = Image.new("RGB", (128, 128), color=(130, 140, 150))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _login_alice(client, headers=None) -> str:
    resp = client.post(
        "/api/login",
        json={"username": "alice", "password": "password123"},
        headers=headers or {},
    )
    assert resp.status_code == 200
    return resp.json()["token"]


def _fetch_audit_events(event_type: str | None = None) -> list[dict]:
    with engine.connect() as conn:
        if event_type:
            rows = conn.execute(
                text(
                    "SELECT id, created_at, username, event_type, channel, client_ip, details "
                    "FROM audit_event WHERE event_type = :et ORDER BY id ASC"
                ),
                {"et": event_type},
            ).mappings().all()
        else:
            rows = conn.execute(
                text(
                    "SELECT id, created_at, username, event_type, channel, client_ip, details "
                    "FROM audit_event ORDER BY id ASC"
                )
            ).mappings().all()
        return [dict(r) for r in rows]


def _stub_face_verify(monkeypatch, *, identity_passed=True, liveness_passed=True, reason="ok"):
    async def fake_verify(session, user, frames, **_kwargs):
        return FaceVerificationResult(
            identity_passed=identity_passed,
            liveness_passed=liveness_passed,
            best_similarity=0.85 if identity_passed else 0.12,
            liveness_score=0.95 if liveness_passed else 0.04,
            reason=reason,
            timings={"total_ms": 5.0},
            real_scores=[0.95 if liveness_passed else 0.04],
            threshold=0.36,
            enforce=True,
            liveness_min=0.5,
            image_size=(640, 480),
            avg_brightness=125.0,
            best_box_w=135,
        )

    monkeypatch.setattr(face_verification, "verify_face_frames", fake_verify)


def test_real_logout_jti_revocation_missing_jti_and_fail_closed(client, monkeypatch):
    token = _login_alice(client)
    claims = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    assert "jti" in claims and claims["jti"]
    assert "iat" in claims

    ok = client.get("/api/state", params={"username": "alice"}, headers={"Authorization": f"Bearer {token}"})
    assert ok.status_code == 200

    # Logout revokes jti
    out = client.post("/api/logout", headers={"Authorization": f"Bearer {token}"})
    assert out.status_code == 200
    assert out.json() == {"success": True}
    assert get_state_store().is_revoked(claims["jti"])

    after_logout = client.get(
        "/api/state",
        params={"username": "alice"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert after_logout.status_code == 401
    assert after_logout.json()["detail"] == "Invalid token. Please log in again."

    # Legacy token without jti is rejected
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    no_jti_token = jwt.encode(
        {"sub": "alice", "iat": now_utc, "exp": now_utc + datetime.timedelta(minutes=30)},
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )
    no_jti_resp = client.get(
        "/api/state",
        params={"username": "alice"},
        headers={"Authorization": f"Bearer {no_jti_token}"},
    )
    assert no_jti_resp.status_code == 401
    assert no_jti_resp.json()["detail"] == "Invalid token. Please log in again."

    # Revocation check errors fail closed (401)
    fresh_token = _login_alice(client)
    monkeypatch.setattr(
        get_state_store(),
        "is_revoked",
        lambda _jti: (_ for _ in ()).throw(ConnectionError("Redis down")),
    )
    fail_closed = client.get(
        "/api/state",
        params={"username": "alice"},
        headers={"Authorization": f"Bearer {fresh_token}"},
    )
    assert fail_closed.status_code == 401
    assert fail_closed.json()["detail"] == "Session could not be verified. Please log in again."

    logout_rows = _fetch_audit_events("logout")
    assert len(logout_rows) == 1
    assert logout_rows[0]["username"] == "alice"


def test_per_user_rate_limits_and_retry_after_headers(client, monkeypatch):
    # 1. /api/login: 10 attempts per user per 15 min
    for _ in range(10):
        r = client.post("/api/login", json={"username": "alice", "password": "wrongpassword"})
        assert r.status_code == 401
    limited_login = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert limited_login.status_code == 429
    assert limited_login.json()["detail"] == "Too many attempts. Please wait a few minutes and try again."
    assert int(limited_login.headers["Retry-After"]) >= 1

    # Bob stays unaffected (per-user limit)
    bob_login = client.post("/api/login", json={"username": "bob", "password": "password123"})
    assert bob_login.status_code == 200
    bob_token = bob_login.json()["token"]

    # 2. /api/face-login: 10 attempts per user per 15 min
    frame = _make_dummy_frame()
    _stub_face_verify(monkeypatch, identity_passed=True, liveness_passed=False, reason="liveness_failed")
    for i in range(10):
        # Also verify unknown user counts in bucket without tripping lockout
        r = client.post("/api/face-login", json={"username": "charlie", "frames": [frame]})
        assert r.status_code == 401
    limited_face = client.post("/api/face-login", json={"username": "charlie", "frames": [frame]})
    assert limited_face.status_code == 429
    assert limited_face.json()["detail"] == rate_limit.RATE_LIMIT_MESSAGE
    assert int(limited_face.headers["Retry-After"]) >= 1

    # 3. Payment approval rate limit (20 shared across /api/transfers/approve-face and face quick transfer)
    monkeypatch.setattr(chat_router, "client", None)
    chat_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {bob_token}"},
        json={"username": "bob", "message": "send 100 to alice", "language": "en-IN"},
    )
    pid = chat_resp.json()["pending_id"]
    for _ in range(15):
        r = client.post(
            "/api/transfers/approve-face",
            headers={"Authorization": f"Bearer {bob_token}"},
            json={"pending_id": pid, "frames": [frame], "confirmed": True},
        )
        assert r.status_code == 403
    for _ in range(5):
        r = client.post(
            "/api/payments/transfer",
            headers={"Authorization": f"Bearer {bob_token}"},
            json={
                "username": "bob",
                "recipient_username": "alice",
                "amount": 50,
                "source_account": "savings",
                "frames": [frame],
            },
        )
        assert r.status_code == 403

    limited_pay = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {bob_token}"},
        json={"pending_id": pid, "frames": [frame], "confirmed": True},
    )
    assert limited_pay.status_code == 429
    assert limited_pay.json()["detail"] == rate_limit.RATE_LIMIT_MESSAGE
    assert int(limited_pay.headers["Retry-After"]) >= 1

    # Verify rate_limited audit rows were written
    rate_rows = _fetch_audit_events("rate_limited")
    endpoints = {row["details"]["endpoint"] for row in rate_rows}
    assert {"/api/login", "/api/face-login", "/api/transfers/approve-face"}.issubset(endpoints)


def test_audit_event_append_only_trigger_forbidden_key_stripping_and_resilience(client, monkeypatch, caplog):
    # X-Forwarded-For extraction
    _login_alice(client, headers={"X-Forwarded-For": "203.0.113.42, 10.0.0.2"})
    login_rows = _fetch_audit_events("login_success")
    assert login_rows[-1]["client_ip"] == "203.0.113.42"
    assert login_rows[-1]["details"]["method"] == "password"

    # Append-only trigger rejects UPDATE and DELETE
    row_id = login_rows[-1]["id"]
    with pytest.raises(DBAPIError, match="append-only"):
        with engine.begin() as conn:
            conn.execute(text("UPDATE audit_event SET event_type = 'tampered' WHERE id = :id"), {"id": row_id})

    with pytest.raises(DBAPIError, match="append-only"):
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM audit_event WHERE id = :id"), {"id": row_id})

    # Forbidden keys stripped cleanly (including nested dicts)
    audit.record_audit_event(
        "mpin_reset",
        username="alice",
        channel="web",
        details={
            "mpin": "1111",
            "password": "password123",
            "security_answer": "fluffy",
            "token": "eyJhbGc...",
            "face_image": "base64data",
            "embedding": [0.1, 0.2],
            "nested": {"entered_mpin": "1111", "frames": ["f1"], "reason": "user_initiated"},
        },
    )
    mpin_reset_rows = _fetch_audit_events("mpin_reset")
    assert len(mpin_reset_rows) == 1
    details = mpin_reset_rows[0]["details"]
    for forbidden in ("mpin", "password", "security_answer", "token", "face_image", "embedding"):
        assert forbidden not in details
    assert "entered_mpin" not in details["nested"]
    assert "frames" not in details["nested"]
    assert details["nested"]["reason"] == "user_initiated"

    # Audit write failure must NOT break requests
    class BrokenEngine:
        def begin(self):
            raise RuntimeError("Audit DB unreachable")

    monkeypatch.setattr(audit, "engine", BrokenEngine())
    with caplog.at_level(logging.WARNING, logger="bankvoiceai.audit"):
        r = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert r.status_code == 200
    assert any("Failed to record audit event" in rec.message for rec in caplog.records)


def test_audit_records_all_transfer_reset_auth_and_lockout_events(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.savings_balance_paise = 2000000
        alice.face_embedding = [0.1] * 128
        alice.face_model_version = payment_auth.face_verification.SFACE_MODEL_VERSION if hasattr(payment_auth, "face_verification") else alice.face_model_version
        session.add(alice)
        session.commit()

    # Use current SFACE_MODEL_VERSION cleanly
    from inference import SFACE_MODEL_VERSION
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.face_model_version = SFACE_MODEL_VERSION
        session.add(alice)
        session.commit()

    # 1. Auth success/failed across password, voice, face
    client.post("/api/login", json={"username": "alice", "password": "wrong"})
    token = _login_alice(client)
    client.post("/api/voice-login", json={"username": "alice", "passphrase": "completely wrong phrase here"})
    client.post("/api/voice-login", json={"username": "alice", "passphrase": "my voice is my secure password"})

    frame = _make_dummy_frame()
    _stub_face_verify(monkeypatch, identity_passed=False, liveness_passed=True, reason="identity_mismatch")
    client.post("/api/face-login", json={"username": "alice", "frames": [frame]})
    _stub_face_verify(monkeypatch, identity_passed=True, liveness_passed=True, reason="ok")
    client.post("/api/face-login", json={"username": "alice", "frames": [frame]})

    # 2. Transfer requested -> rejected (liveness_failed, identity, wrong_mpin, insufficient_funds, cap) -> approved
    c_req = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 300 to bob", "language": "en-IN"},
    )
    pid1 = c_req.json()["pending_id"]
    _stub_face_verify(monkeypatch, identity_passed=True, liveness_passed=False, reason="liveness_failed")
    assert client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pid1, "frames": [frame], "confirmed": True},
    ).status_code == 403

    _stub_face_verify(monkeypatch, identity_passed=True, liveness_passed=True, reason="ok")
    ok_face = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pid1, "frames": [frame], "confirmed": True},
    )
    assert ok_face.status_code == 200

    # Wrong MPIN in chat + then cancel -> cancelled
    client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 200 to bob", "language": "en-IN"},
    )
    client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "9999", "language": "en-IN"},
    )
    client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "cancel", "language": "en-IN"},
    )

    # Expired pending transfer
    c_exp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 100 to bob", "language": "en-IN"},
    )
    exp_pid = c_exp.json()["pending_id"]
    exp_info = get_state_store().get_pending_transfer("alice")
    exp_info["created_at"] = time.time() - (payment_auth.PENDING_TRANSFER_TTL_SECONDS + 10)
    get_state_store().set_pending_transfer("alice", exp_info)
    assert client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": exp_pid, "frames": [frame]},
    ).status_code == 410

    # Insufficient funds on chat typed-MPIN (force simulation pending creation to exercise MPIN execution audit path)
    with monkeypatch.context() as m:
        m.setattr(chat_router.fast_path, "try_handle_fast_path", lambda *_a, **_kw: None)
        c_insuff = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"username": "alice", "message": "send 9000 from checking to bob", "language": "en-IN"},
        )
    assert c_insuff.json()["pending_transfer"] is True
    client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": "en-IN"},
    )

    # 3. Quick transfers: approved + rejected (limit + wrong_mpin + lockout_started)
    qt_ok = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": 150,
            "source_account": "savings",
            "frames": [frame],
        },
    )
    assert qt_ok.status_code == 200

    # Settings resets: voice_reset, face_reset, password_reset
    monkeypatch.setattr(
        "routers.auth._compute_face_embedding_for_enrollment",
        lambda _b64: _async_return(([0.1] * 128, SFACE_MODEL_VERSION)),
    )
    # Reset MPIN failure counter first via a correct quick transfer with MPIN
    client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "recipient_username": "bob", "amount": 50, "source_account": "savings", "mpin": "1111"},
    )
    assert client.post(
        "/api/settings/reset-voice",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "new_voice_phrase": "new secure voice phrase",
        },
    ).status_code == 200
    assert client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "face_image_base64": frame,
        },
    ).status_code == 200
    assert client.post(
        "/api/forgot-password/reset",
        json={"username": "alice", "security_answer": "Spot", "new_password": "maple-river-849"},
    ).status_code == 200

    # Trigger lockout_started with 5 wrong MPINs
    for _ in range(5):
        client.post(
            "/api/payments/transfer",
            headers={"Authorization": f"Bearer {token}"},
            json={"username": "alice", "recipient_username": "bob", "amount": 50, "source_account": "savings", "mpin": "9999"},
        )

    events = _fetch_audit_events()
    seen_types = {e["event_type"] for e in events}
    expected_types = {
        "login_success",
        "login_failed",
        "transfer_requested",
        "transfer_approved",
        "transfer_rejected",
        "transfer_cancelled",
        "transfer_expired",
        "quick_transfer",
        "voice_reset",
        "face_reset",
        "password_reset",
        "lockout_started",
    }
    assert expected_types.issubset(seen_types), f"Missing event types: {expected_types - seen_types}"

    approved_rows = [e for e in events if e["event_type"] == "transfer_approved"]
    assert approved_rows and approved_rows[0]["details"].get("tx_id") is not None
    qt_approved = [e for e in events if e["event_type"] == "quick_transfer" and e["details"].get("status") == "approved"]
    assert qt_approved and qt_approved[0]["details"].get("tx_id") is not None

    rejected_reasons = {e["details"]["reason"] for e in events if e["event_type"] == "transfer_rejected"}
    assert {"liveness_failed", "wrong_mpin", "insufficient_funds"}.issubset(rejected_reasons)


async def _async_return(val):
    return val
