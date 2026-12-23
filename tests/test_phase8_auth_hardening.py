import base64
import io
from pathlib import Path
import tempfile

import pytest
from PIL import Image
from sqlalchemy import create_engine, text
from sqlmodel import Session, select

import rate_limit
from database import engine
from inference import SFACE_MODEL_VERSION
from models import UserTable
import routers.auth as auth_router
import routers.chat as chat_router
from scripts.migrate_8_drop_voice_passphrase import drop_voice_passphrase_column
from scripts.migrate_8_hash_legacy_credentials import hash_legacy_credentials_in_db
from utils import hash_credential, verify_credential


ROOT = Path(__file__).resolve().parent.parent


def _login(client, username: str = "alice", password: str = "password123", **kwargs):
    payload = {"username": username, "password": password}
    if "language" in kwargs:
        payload["language"] = kwargs.pop("language")
    return client.post("/api/login", json=payload, **kwargs)


def _dummy_face_b64() -> str:
    img = Image.new("RGB", (160, 160), color=(140, 140, 140))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fetch_audit_rows(event_type: str) -> list[dict]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT username, event_type, channel, client_ip, details "
                "FROM audit_event WHERE event_type = :et ORDER BY id ASC"
            ),
            {"et": event_type},
        ).mappings().all()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Step 1: Voice passphrase removal & remaining voice/chat features intact
# ---------------------------------------------------------------------------


def test_voice_login_and_reset_voice_endpoints_removed(client):
    token = _login(client).json()["token"]
    assert client.post(
        "/api/voice-login",
        json={"username": "alice", "passphrase": "my voice is my secure password"},
    ).status_code == 404
    assert client.post(
        "/api/reset-voice",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "security_answer": "Spot", "mpin": "1111", "new_voice_phrase": "new phrase"},
    ).status_code == 404
    assert client.post(
        "/api/settings/reset-voice",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "new_voice_phrase": "new phrase",
        },
    ).status_code == 404


def test_register_without_passphrase_and_voice_chat_fast_path_still_work(client, monkeypatch):
    reg_resp = client.post(
        "/api/register",
        json={
            "username": "phase8user",
            "name": "Phase Eight",
            "password": "forest-lantern-849",
            "mpin": "4825",
            "security_question": "What is your favorite book?",
            "security_answer": "Dune",
        },
    )
    assert reg_resp.status_code == 200
    body = reg_resp.json()
    assert body["success"] is True
    token = body["token"]

    # Voice chat command / fast path continues to work after removing voice-passphrase login
    monkeypatch.setattr(chat_router, "client", None)
    chat_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "phase8user", "message": "what is my balance", "language": "en-IN"},
    )
    assert chat_resp.status_code == 200
    assert "Savings Account" in chat_resp.json()["response"]


def test_frontend_removed_voice_login_ui():
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    css = (ROOT / "static" / "style.css").read_text(encoding="utf-8")

    for forbidden in (
        "voice-login-btn",
        "voice-2fa-modal",
        "reset-voice-modal",
        "register-passphrase",
        "/api/voice-login",
        "/api/settings/reset-voice",
    ):
        assert forbidden not in html
        assert forbidden not in js

    for css_selector in (".voice-login-section", ".voice-2fa-content"):
        assert css_selector not in css


# ---------------------------------------------------------------------------
# Step 2: Uniform non-enumerating responses across all auth endpoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["en-in", "hi-in", "mr-in"])
def test_login_unknown_user_and_wrong_password_identical(client, lang):
    unk = _login(client, username="nonexistent_p8", password="wrongpassword1", language=lang)
    bad = _login(client, username="alice", password="wrongpassword1", language=lang)
    assert unk.status_code == 401
    assert bad.status_code == 401
    assert unk.json() == bad.json()

    audit_rows = _fetch_audit_rows("login_failed")
    reasons = [r["details"].get("reason") for r in audit_rows[-2:]]
    assert reasons == ["unknown_user", "invalid_credentials"]


@pytest.mark.parametrize("lang", ["en-in", "hi-in", "mr-in"])
def test_face_login_unknown_user_and_wrong_face_identical(client, monkeypatch, lang):
    frame = _dummy_face_b64()
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.face_embedding = [1.0] + [0.0] * 127
        alice.face_model_version = SFACE_MODEL_VERSION
        session.add(alice)
        session.commit()

    class WrongFaceStub:
        def embed(self, _img, return_box_width=False):
            vec = [0.0] * 128
            vec[1] = 1.0
            return (vec, 140.0) if return_box_width else vec

        def extract_face(self, _img):
            import numpy as np

            return {
                "embedding": [0.0, 1.0] + [0.0] * 126,
                "face_box": [10.0, 10.0, 140.0, 140.0],
                "bgr": np.zeros((160, 160, 3), dtype=np.uint8),
            }

    class LiveStub:
        def score(self, _bgr, _box):
            return 0.95

    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: WrongFaceStub())
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: LiveStub())

    unk = client.post(
        "/api/face-login",
        json={"username": "no_such_face_user", "frames": [frame], "language": lang},
    )
    bad = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": [frame], "language": lang},
    )
    assert unk.status_code == 401
    assert bad.status_code == 401
    assert unk.json() == bad.json()


@pytest.mark.parametrize("lang", ["en-in", "hi-in", "mr-in"])
def test_forgot_password_reset_unknown_user_and_wrong_answer_identical(client, lang):
    unk = client.post(
        "/api/forgot-password/reset",
        json={
            "username": "no_such_reset_user",
            "security_answer": "whatever",
            "new_password": "forest-lantern-849",
            "language": lang,
        },
    )
    bad = client.post(
        "/api/forgot-password/reset",
        json={
            "username": "alice",
            "security_answer": "totally wrong answer",
            "new_password": "forest-lantern-849",
            "language": lang,
        },
    )
    assert unk.status_code == 400
    assert bad.status_code == 400
    assert unk.json() == bad.json()


def test_reset_face_other_real_vs_nonexistent_user_identical(client):
    token = _login(client).json()["token"]
    frame = _dummy_face_b64()
    other_real = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "bob", "security_answer": "x", "mpin": "1111", "face_image_base64": frame},
    )
    other_fake = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "no_such_user", "security_answer": "x", "mpin": "1111", "face_image_base64": frame},
    )
    assert other_real.status_code == 403
    assert other_fake.status_code == 403
    assert other_real.json() == other_fake.json()


# ---------------------------------------------------------------------------
# Step 3: Per-IP rate limits & TRUSTED_PROXY X-Forwarded-For handling
# ---------------------------------------------------------------------------


def test_ip_rate_limit_combined_auth_spraying_and_trusted_proxy(client, monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY", "true")
    ip_a = {"X-Forwarded-For": "198.51.100.10"}
    ip_b = {"X-Forwarded-For": "198.51.100.11"}

    # 30 requests split across /api/login and /api/face-login for distinct usernames from IP A
    frame = _dummy_face_b64()
    for i in range(15):
        r1 = _login(client, username=f"spray_login_{i}", password="wrongpassword1", headers=ip_a)
        assert r1.status_code == 401
        r2 = client.post(
            "/api/face-login",
            json={"username": f"spray_face_{i}", "frames": [frame]},
            headers=ip_a,
        )
        assert r2.status_code == 401

    # 31st request from IP A hits 429 with Retry-After and records audit_event("rate_limited")
    blocked = _login(client, username="alice", password="password123", headers=ip_a)
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert blocked.json()["detail"] == rate_limit.RATE_LIMIT_MESSAGE

    # Different IP still succeeds
    allowed_other_ip = _login(client, username="alice", password="password123", headers=ip_b)
    assert allowed_other_ip.status_code == 200

    limited_rows = _fetch_audit_rows("rate_limited")
    assert any(
        r["details"].get("endpoint") == "/api/login" and r["details"].get("scope") == "ip"
        for r in limited_rows
    )


def test_spoofed_xff_ignored_when_trusted_proxy_off(client, monkeypatch):
    monkeypatch.delenv("TRUSTED_PROXY", raising=False)

    # Spray 30 distinct users while rotating fake X-Forwarded-For headers from the same socket
    for i in range(30):
        resp = _login(
            client,
            username=f"spoof_user_{i}",
            password="wrongpassword1",
            headers={"X-Forwarded-For": f"203.0.113.{i + 1}"},
        )
        assert resp.status_code == 401

    # 31st request with another spoofed X-Forwarded-For must STILL be blocked by the socket IP limit
    blocked = _login(
        client,
        username="alice",
        password="password123",
        headers={"X-Forwarded-For": "203.0.113.250"},
    )
    assert blocked.status_code == 429


def test_ip_rate_limit_forgot_password_and_register(client, monkeypatch):
    monkeypatch.setenv("TRUSTED_PROXY", "true")
    ip_a = {"X-Forwarded-For": "198.51.100.77"}
    ip_b = {"X-Forwarded-For": "198.51.100.78"}

    # Forgot-password reset: 10 per 15 min per IP
    for i in range(10):
        r = client.post(
            "/api/forgot-password/reset",
            json={
                "username": f"reset_spray_{i}",
                "security_answer": "nope",
                "new_password": "forest-lantern-849",
            },
            headers=ip_a,
        )
        assert r.status_code == 400

    blocked_reset = client.post(
        "/api/forgot-password/reset",
        json={
            "username": "reset_spray_99",
            "security_answer": "nope",
            "new_password": "forest-lantern-849",
        },
        headers=ip_a,
    )
    assert blocked_reset.status_code == 429
    assert int(blocked_reset.headers["Retry-After"]) >= 1

    # Different IP is unaffected
    ok_other_reset = client.post(
        "/api/forgot-password/reset",
        json={
            "username": "alice",
            "security_answer": "Spot",
            "new_password": "forest-lantern-849",
        },
        headers=ip_b,
    )
    assert ok_other_reset.status_code == 200

    # Register: 10 per hour per IP (invalid inputs still count cleanly or mix of valid/invalid)
    for i in range(10):
        reg = client.post(
            "/api/register",
            json={
                "username": f"ipreguser_{i}",
                "name": "Reg Tester",
                "password": "forest-lantern-849",
                "mpin": "4825",
                "security_question": "Pet?",
                "security_answer": "Rex",
            },
            headers=ip_a,
        )
        assert reg.status_code == 200

    blocked_reg = client.post(
        "/api/register",
        json={
            "username": "ipreguser_blocked",
            "name": "Reg Tester",
            "password": "forest-lantern-849",
            "mpin": "4825",
            "security_question": "Pet?",
            "security_answer": "Rex",
        },
        headers=ip_a,
    )
    assert blocked_reg.status_code == 429
    assert int(blocked_reg.headers["Retry-After"]) >= 1

    # Different IP can still register
    ok_other_reg = client.post(
        "/api/register",
        json={
            "username": "ipreguser_other",
            "name": "Reg Tester",
            "password": "forest-lantern-849",
            "mpin": "4825",
            "security_question": "Pet?",
            "security_answer": "Rex",
        },
        headers=ip_b,
    )
    assert ok_other_reg.status_code == 200

    endpoints = {r["details"].get("endpoint") for r in _fetch_audit_rows("rate_limited")}
    assert {"/api/forgot-password/reset", "/api/register"}.issubset(endpoints)


# ---------------------------------------------------------------------------
# Step 4: Credential case sensitivity & idempotent Phase 8 migration scripts
# ---------------------------------------------------------------------------


def test_verify_credential_case_sensitivity_by_kind():
    # Passwords (legacy plaintext & Argon2id): case-sensitive
    migrated = []
    assert verify_credential("secret123", "Secret123", kind="password") is False
    assert verify_credential("Secret123", "Secret123", kind="password", on_success_callback=migrated.append) is True
    assert len(migrated) == 1 and migrated[0].startswith("$argon2id$")

    pw_hash = hash_credential("Secret123", kind="password")
    assert verify_credential("secret123", pw_hash, kind="password") is False
    assert verify_credential("Secret123", pw_hash, kind="password") is True

    # MPIN (legacy plaintext & Argon2id): case-sensitive
    assert verify_credential("abcd", "Abcd", kind="mpin") is False
    assert verify_credential("Abcd", "Abcd", kind="mpin") is True

    # Security answers (legacy plaintext & Argon2id): case-insensitive
    ans_migrated = []
    assert verify_credential("mumbai", "Mumbai", kind="answer", on_success_callback=ans_migrated.append) is True
    assert len(ans_migrated) == 1 and ans_migrated[0].startswith("$argon2id$")
    assert verify_credential("MUMBAI", ans_migrated[0], kind="answer") is True
    assert verify_credential("mumbai", ans_migrated[0], kind="answer") is True

    ans_hash = hash_credential("Mumbai", kind="answer")
    assert verify_credential("MUMBAI", ans_hash, kind="answer") is True
    assert verify_credential("mumbai", ans_hash, kind="answer") is True
    assert verify_credential("delhi", ans_hash, kind="answer") is False


def test_login_endpoint_enforces_case_sensitive_legacy_password(client):
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.password = "Secret123"
        session.add(alice)
        session.commit()

    assert _login(client, username="alice", password="secret123").status_code == 401
    ok = _login(client, username="alice", password="Secret123")
    assert ok.status_code == 200

    # Auto-migrated to Argon2id and still case-sensitive
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.password.startswith("$argon2id$")
    assert _login(client, username="alice", password="secret123").status_code == 401


def test_phase8_migration_scripts_idempotent():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp_dir:
        db_file = Path(tmp_dir) / "phase8_mig.db"
        mig_engine = create_engine(f"sqlite:///{db_file}")
        try:
            with mig_engine.begin() as conn:
                conn.execute(
                    text(
                        'CREATE TABLE "user" ('
                        "username TEXT PRIMARY KEY, "
                        "password TEXT NOT NULL, "
                        "voice_passphrase TEXT, "
                        "mpin TEXT NOT NULL, "
                        "security_answer TEXT"
                        ")"
                    )
                )
                conn.execute(
                    text(
                        'INSERT INTO "user" (username, password, voice_passphrase, mpin, security_answer) '
                        "VALUES (:u1, :p1, :v1, :m1, :a1), (:u2, :p2, :v2, :m2, :a2)"
                    ),
                    {
                        "u1": "legacy1",
                        "p1": "Secret123",
                        "v1": "old phrase",
                        "m1": "4825",
                        "a1": "Mumbai",
                        "u2": "hashed1",
                        "p2": hash_credential("AlreadyHashed1", kind="password"),
                        "v2": "old phrase 2",
                        "m2": hash_credential("7391", kind="mpin"),
                        "a2": hash_credential("Delhi", kind="answer"),
                    },
                )

            assert drop_voice_passphrase_column(mig_engine) == "dropped"
            assert drop_voice_passphrase_column(mig_engine) == "already dropped"

            first_counts = hash_legacy_credentials_in_db(mig_engine)
            assert first_counts == {
                "passwords_hashed": 1,
                "mpins_hashed": 1,
                "answers_hashed": 1,
                "users_updated": 1,
            }
            second_counts = hash_legacy_credentials_in_db(mig_engine)
            assert second_counts == {
                "passwords_hashed": 0,
                "mpins_hashed": 0,
                "answers_hashed": 0,
                "users_updated": 0,
            }

            with mig_engine.connect() as conn:
                row = conn.execute(
                    text('SELECT password, mpin, security_answer FROM "user" WHERE username = :u'),
                    {"u": "legacy1"},
                ).mappings().one()
            assert row["password"].startswith("$argon2id$")
            assert verify_credential("Secret123", row["password"], kind="password") is True
            assert verify_credential("secret123", row["password"], kind="password") is False
            assert verify_credential("4825", row["mpin"], kind="mpin") is True
            assert verify_credential("mumbai", row["security_answer"], kind="answer") is True
            assert verify_credential("MUMBAI", row["security_answer"], kind="answer") is True
        finally:
            mig_engine.dispose()


# ---------------------------------------------------------------------------
# Approval wording matches real auth_method (face / face+mpin / mpin)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lang,expected_face_prefix,expected_face_mpin_prefix,expected_mpin_prefix",
    [
        ("en-in", "Face verified.", "Face and MPIN verified.", "MPIN verified successfully."),
        ("hi-in", "चेहरा सत्यापित हो गया।", "चेहरा और एमपीआईएन सत्यापित हो गए।", "एमपीआईएन सफलतापूर्वक सत्यापित किया गया।"),
    ],
)
def test_transfer_approval_message_matches_real_auth_method(
    client,
    monkeypatch,
    lang,
    expected_face_prefix,
    expected_face_mpin_prefix,
    expected_mpin_prefix,
):
    from types import SimpleNamespace
    import face_verification
    from models import TransactionTable

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.savings_balance_paise = 2000000  # Rs 20,000
        alice.face_embedding = [1.0] + [0.0] * 127
        alice.face_model_version = SFACE_MODEL_VERSION
        session.add(alice)
        session.commit()

    async def _ok_face(*_args, **_kwargs):
        return SimpleNamespace(
            identity_passed=True,
            liveness_passed=True,
            best_similarity=0.9,
            liveness_score=0.95,
            reason="ok",
            timings={"total_ms": 1.0},
            threshold=0.35,
            enforce=True,
            liveness_min=0.5,
            image_size=(640, 480),
            avg_brightness=120.0,
            best_box_w=160,
            real_scores=[0.95],
        )

    monkeypatch.setattr(face_verification, "verify_face_frames", _ok_face)
    monkeypatch.setattr(chat_router, "client", None)

    token = _login(client).json()["token"]
    frame = _dummy_face_b64()

    # 1. Face-only transfer (<= Rs 5,000)
    p1 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 200 to bob", "language": lang},
    ).json()
    assert p1["required_approval"] == "face"
    r1 = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": p1["pending_id"], "frames": [frame], "confirmed": True},
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["auth_method"] == "face"
    assert body1["response"].startswith(expected_face_prefix)
    assert "MPIN" not in body1["response"] and "एमपीआईएन" not in body1["response"]

    # 2. Face + MPIN transfer (> Rs 5,000)
    p2 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 6000 to bob", "language": lang},
    ).json()
    assert p2["required_approval"] == "face+mpin"
    r2 = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": p2["pending_id"], "frames": [frame], "mpin": "1111", "confirmed": True},
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["auth_method"] == "face+mpin"
    assert body2["response"].startswith(expected_face_mpin_prefix)

    # 3. Typed MPIN fallback in chat
    p3 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 100 to bob", "language": lang},
    ).json()
    assert p3["pending_transfer"] is True
    r3 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": lang},
    )
    assert r3.status_code == 200
    body3 = r3.json()
    assert body3["pending_transfer"] is False
    assert body3["response"].startswith(expected_mpin_prefix)

    # Verify ledger auth_method matches the wording order
    with Session(engine) as session:
        debits = session.exec(
            select(TransactionTable)
            .where(TransactionTable.username == "alice", TransactionTable.type.ilike("debit"))
            .order_by(TransactionTable.id.desc())
            .limit(3)
        ).all()
        assert [d.auth_method for d in debits] == ["mpin", "face+mpin", "face"]

    # Private voice mode spoken cues remain intact in static/app.js
    js = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    assert "'pm-cue-done-private': 'Payment done.'" in js
