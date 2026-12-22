import base64
import datetime
import io
import logging
import threading
import time

import pytest
from PIL import Image
from sqlmodel import Session, select

import assistant
import face_verification
import payment_auth
import routers.chat as chat_router
from database import engine
from face_verification import FaceVerificationResult
from models import TransactionTable, UserTable
from money import to_paise
from state_store import get_state_store
from transfers import FaceApprovalNotAllowed, TransferError, execute_transfer


def _login_user(client, username: str = "alice", password: str = "password123") -> str:
    resp = client.post("/api/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return resp.json()["token"]


def _make_dummy_frame() -> str:
    img = Image.new("RGB", (128, 128), color=(130, 140, 150))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _set_user_balance(username: str, savings: float) -> None:
    with Session(engine) as session:
        user = session.exec(select(UserTable).where(UserTable.username == username)).first()
        user.savings_balance_paise = to_paise(savings, allow_zero=True)
        user.failed_face_attempts = 0
        user.face_locked_until = None
        user.failed_mpin_attempts = 0
        user.mpin_locked_until = None
        session.add(user)
        session.commit()


def _stub_verifier(monkeypatch, *, identity_passed=True, liveness_passed=True, reason="ok"):
    calls = {"count": 0}

    async def fake_verify(session, user, frames, **_kwargs):
        calls["count"] += 1
        return FaceVerificationResult(
            identity_passed=identity_passed,
            liveness_passed=liveness_passed,
            best_similarity=0.82 if identity_passed else 0.14,
            liveness_score=0.94 if liveness_passed else 0.03,
            reason=reason,
            timings={"total_ms": 12.5},
            real_scores=[0.94 if liveness_passed else 0.03],
            threshold=0.36,
            enforce=True,
            liveness_min=0.5,
            image_size=(640, 480),
            avg_brightness=110.0,
            best_box_w=140,
        )

    monkeypatch.setattr(face_verification, "verify_face_frames", fake_verify)
    return calls


def _create_pending_via_chat(client, token: str, amount: float, recipient: str = "bob") -> dict:
    # Ensure simulation fallback path creates pending transfer cleanly without external Gemini calls
    client.app  # ensure app initialized
    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": f"send {amount:g} to {recipient}", "language": "en-IN"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pending_transfer"] is True
    assert "pending_id" in data and data["pending_id"]
    assert data["required_approval"] in ("face", "face+mpin")
    return data


def test_face_only_success_at_5000_and_requires_mpin_at_5001(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    _set_user_balance("alice", 20000.0)
    token = _login_user(client)
    frame = _make_dummy_frame()
    _stub_verifier(monkeypatch, identity_passed=True, liveness_passed=True, reason="ok")

    # 1. Exact limit 5000 -> required == "face" and succeeds via /api/transfers/approve-face without MPIN
    pending_5000 = _create_pending_via_chat(client, token, 5000)
    assert pending_5000["required_approval"] == "face"

    ok = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pending_5000["pending_id"], "frames": [frame], "confirmed": True},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["success"] is True
    assert body["auth_method"] == "face"
    assert body["pending_transfer"] is False
    assert "5000.00" in body["response"]
    assert body["state"]["balances"]["savings"] == pytest.approx(15000.0)

    # Verify sender debit row has auth_method="face" while recipient credit row stays None
    with Session(engine) as session:
        alice_debit = session.exec(
            select(TransactionTable)
            .where(TransactionTable.username == "alice", TransactionTable.type.ilike("debit"))
            .order_by(TransactionTable.id.desc())
        ).first()
        bob_credit = session.exec(
            select(TransactionTable)
            .where(TransactionTable.username == "bob", TransactionTable.type.ilike("credit"))
            .order_by(TransactionTable.id.desc())
        ).first()
        assert alice_debit is not None and alice_debit.auth_method == "face"
        assert bob_credit is not None and bob_credit.auth_method is None

    # 2. Above per-tx limit (5001) -> required == "face+mpin", missing MPIN gets 400, with MPIN succeeds
    pending_5001 = _create_pending_via_chat(client, token, 5001)
    assert pending_5001["required_approval"] == "face+mpin"

    no_mpin = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pending_5001["pending_id"], "frames": [frame], "confirmed": True},
    )
    assert no_mpin.status_code == 400
    assert no_mpin.json()["detail"] == "MPIN required for this transfer."

    wrong_mpin = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pending_5001["pending_id"], "frames": [frame], "mpin": "9999", "confirmed": True},
    )
    assert wrong_mpin.status_code == 400
    assert wrong_mpin.json()["detail"] == "Incorrect MPIN."

    good_5001 = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pending_5001["pending_id"], "frames": [frame], "mpin": "1111", "confirmed": True},
    )
    assert good_5001.status_code == 200
    assert good_5001.json()["auth_method"] == "face+mpin"

    with Session(engine) as session:
        alice_debit = session.exec(
            select(TransactionTable)
            .where(TransactionTable.username == "alice", TransactionTable.type.ilike("debit"))
            .order_by(TransactionTable.id.desc())
        ).first()
        assert alice_debit.amount_paise == 500100
        assert alice_debit.auth_method == "face+mpin"


def test_rolling_cap_and_mpin_reset_and_approval_requirements_endpoint(client, monkeypatch):
    _set_user_balance("alice", 30000.0)
    token = _login_user(client)
    frame = _make_dummy_frame()
    _stub_verifier(monkeypatch, identity_passed=True, liveness_passed=True, reason="ok")

    # Old (>24h ago) face transfer must NOT count toward rolling cap
    old_date = (datetime.datetime.now() - datetime.timedelta(hours=25)).strftime("%Y-%m-%d %H:%M")
    with Session(engine) as session:
        session.add(
            TransactionTable(
                username="alice",
                date=old_date,
                type="Debit",
                amount_paise=950000,
                description="Old face transfer",
                category="Transfers",
                channel="Voice",
                auth_method="face",
            )
        )
        session.commit()

    req0 = client.get(
        "/api/payments/approval-requirements",
        params={"amount": 4000},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert req0.status_code == 200
    assert req0.json() == {
        "required": "face",
        "reason": None,
        "rolling_total": 0.0,
        "face_only_max": 5000.0,
        "face_only_cap": 10000.0,
        "face_only_remaining": 10000.0,
    }

    # 4000 + 4000 via face-only succeed
    for _ in range(2):
        r = client.post(
            "/api/payments/transfer",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "username": "alice",
                "recipient_username": "bob",
                "amount": 4000,
                "source_account": "savings",
                "frames": [frame],
            },
        )
        assert r.status_code == 200
        assert r.json()["success"] is True

    # Remaining is 2000 -> amount=2000 says "face", amount=3000 says "face+mpin"
    req_2k = client.get(
        "/api/payments/approval-requirements",
        params={"amount": 2000},
        headers={"Authorization": f"Bearer {token}"},
    )
    req_3k = client.get(
        "/api/payments/approval-requirements",
        params={"amount": 3000},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert req_2k.json() == {
        "required": "face",
        "reason": None,
        "rolling_total": 8000.0,
        "face_only_max": 5000.0,
        "face_only_cap": 10000.0,
        "face_only_remaining": 2000.0,
    }
    assert req_3k.json() == {
        "required": "face+mpin",
        "reason": "over_rolling_cap",
        "rolling_total": 8000.0,
        "face_only_max": 5000.0,
        "face_only_cap": 10000.0,
        "face_only_remaining": 2000.0,
    }

    # Attempting 3000 with face only fails (400 MPIN required)
    need_mpin = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": 3000,
            "source_account": "savings",
            "frames": [frame],
        },
    )
    assert need_mpin.status_code == 400
    assert need_mpin.json()["detail"] == "MPIN required for this transfer."

    # Completing an MPIN-approved transfer resets the rolling cap back to 10000
    mpin_reset = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": 3000,
            "source_account": "savings",
            "mpin": "1111",
        },
    )
    assert mpin_reset.status_code == 200
    assert mpin_reset.json()["success"] is True

    req_after_reset = client.get(
        "/api/payments/approval-requirements",
        params={"amount": 5000},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert req_after_reset.json() == {
        "required": "face",
        "reason": None,
        "rolling_total": 0.0,
        "face_only_max": 5000.0,
        "face_only_cap": 10000.0,
        "face_only_remaining": 10000.0,
    }


def test_execute_transfer_enforces_face_limits_and_concurrent_cap_atomically():
    _set_user_balance("alice", 30000.0)

    # 1. Direct execute_transfer refuses auth_method='face' over per-tx max (5001)
    with Session(engine) as session:
        with pytest.raises(FaceApprovalNotAllowed, match="MPIN required for this transfer."):
            execute_transfer(
                session,
                "alice",
                "bob",
                500100,
                "savings",
                "web",
                auth_method="face",
            )

    # 2. Direct execute_transfer refuses auth_method='face' over rolling cap (4000+4000+3000)
    with Session(engine) as session:
        execute_transfer(session, "alice", "bob", 400000, "savings", "web", auth_method="face")
        execute_transfer(session, "alice", "bob", 400000, "savings", "web", auth_method="face")
        with pytest.raises(FaceApprovalNotAllowed, match="MPIN required for this transfer."):
            execute_transfer(session, "alice", "bob", 300000, "savings", "web", auth_method="face")

    # 3. Concurrency: seed 2000 face-only spent (so 8000 remaining), then fire two concurrent 4500 face transfers.
    # Repeated 10 times; exactly one succeeds and one raises FaceApprovalNotAllowed.
    for iteration in range(10):
        with Session(engine) as session:
            alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
            bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
            alice.savings_balance_paise = 2000000
            bob.savings_balance_paise = 300000
            session.add_all([alice, bob])
            session.commit()
            # Clear earlier debits by anchoring with an MPIN transfer, then a 2000 face-only transfer
            execute_transfer(session, "alice", "bob", 1000, "savings", "web", auth_method="mpin")
            execute_transfer(session, "alice", "bob", 200000, "savings", "web", auth_method="face")

        barrier = threading.Barrier(2)
        results = []
        errors = []
        lock = threading.Lock()

        def worker():
            with Session(engine) as s:
                barrier.wait(timeout=10)
                try:
                    res = execute_transfer(s, "alice", "bob", 450000, "savings", "web", auth_method="face")
                    with lock:
                        results.append(res)
                except Exception as exc:
                    with lock:
                        errors.append(exc)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        assert not t1.is_alive() and not t2.is_alive()

        assert len(results) == 1, f"Iteration {iteration}: expected 1 success, got {results} (errors={errors})"
        assert len(errors) == 1 and isinstance(errors[0], FaceApprovalNotAllowed)

        with Session(engine) as session:
            alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
            assert alice.savings_balance_paise == 2000000 - 1000 - 200000 - 450000


def test_pending_transfer_mismatch_expiry_and_single_use(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    _set_user_balance("alice", 10000.0)
    token = _login_user(client)
    frame = _make_dummy_frame()
    _stub_verifier(monkeypatch, identity_passed=True, liveness_passed=True, reason="ok")

    # 1. No pending transfer -> 404
    no_pending = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": "missing-id", "frames": [frame]},
    )
    assert no_pending.status_code == 404

    # 2. Wrong pending_id -> 404
    pending = _create_pending_via_chat(client, token, 500)
    wrong_id = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": "wrong-id", "frames": [frame]},
    )
    assert wrong_id.status_code == 404
    assert get_state_store().has_pending_transfer("alice")

    # 3. Single use -> first succeeds, second with same pending_id returns 404
    ok = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pending["pending_id"], "frames": [frame], "confirmed": True},
    )
    assert ok.status_code == 200
    assert not get_state_store().has_pending_transfer("alice")

    reuse = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pending["pending_id"], "frames": [frame], "confirmed": True},
    )
    assert reuse.status_code == 404

    # 4. Expired pending via approve-face -> 410 and deleted
    pending_exp1 = _create_pending_via_chat(client, token, 500)
    exp1_info = get_state_store().get_pending_transfer("alice")
    exp1_info["created_at"] = time.time() - (payment_auth.PENDING_TRANSFER_TTL_SECONDS + 10)
    get_state_store().set_pending_transfer("alice", exp1_info)
    exp_resp = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pending_exp1["pending_id"], "frames": [frame], "confirmed": True},
    )
    assert exp_resp.status_code == 410
    assert exp_resp.json()["detail"] == "This transfer request expired. Please ask again."
    assert not get_state_store().has_pending_transfer("alice")

    # 5. Expired pending via typed-MPIN chat path -> cleared, says expired, redacts MPIN
    _create_pending_via_chat(client, token, 500)
    exp2_info = get_state_store().get_pending_transfer("alice")
    exp2_info["created_at"] = time.time() - (payment_auth.PENDING_TRANSFER_TTL_SECONDS + 10)
    get_state_store().set_pending_transfer("alice", exp2_info)
    chat_exp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": "en-IN"},
    )
    assert chat_exp.status_code == 200
    assert chat_exp.json()["pending_transfer"] is False
    assert "expired" in chat_exp.json()["response"].lower()
    assert not get_state_store().has_pending_transfer("alice")
    history_text = " ".join(m.content for m in get_state_store().get_chat_history("alice"))
    assert "1111" not in history_text
    assert "[MPIN entered]" in history_text


def test_liveness_vs_identity_failures_and_3rd_failure_409_keeps_typed_mpin_working(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    _set_user_balance("alice", 10000.0)
    token = _login_user(client)
    frame = _make_dummy_frame()

    pending = _create_pending_via_chat(client, token, 700)
    pid = pending["pending_id"]

    # 1. Liveness failure -> 403 guidance (not 401 so client stays logged in), does NOT increment lockout
    _stub_verifier(monkeypatch, identity_passed=True, liveness_passed=False, reason="liveness_failed")
    for _ in range(4):
        live_fail = client.post(
            "/api/transfers/approve-face",
            headers={"Authorization": f"Bearer {token}"},
            json={"pending_id": pid, "frames": [frame], "confirmed": True},
        )
        assert live_fail.status_code == 403
        assert live_fail.json() == {
            "detail": "Face not verified. Please look directly at the camera.",
            "code": "face_not_verified",
        }

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 0
    assert get_state_store().get_pending_transfer("alice")["face_failures"] == 0

    # 2. Identity failures count globally and per-pending; 1st and 2nd -> 403, 3rd -> 409 and keeps pending
    _stub_verifier(monkeypatch, identity_passed=False, liveness_passed=True, reason="identity_mismatch")
    for attempt in (1, 2):
        r = client.post(
            "/api/transfers/approve-face",
            headers={"Authorization": f"Bearer {token}"},
            json={"pending_id": pid, "frames": [frame], "confirmed": True},
        )
        assert r.status_code == 403
        assert r.json() == {
            "detail": "Face not recognised.",
            "code": "face_not_recognised",
        }
        assert get_state_store().get_pending_transfer("alice")["face_failures"] == attempt

    # Same JWT still works cleanly after 403 payment face failures
    assert client.get(
        "/api/state",
        params={"username": "alice"},
        headers={"Authorization": f"Bearer {token}"},
    ).status_code == 200

    third = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pid, "frames": [frame], "confirmed": True},
    )
    assert third.status_code == 409
    assert third.json()["detail"] == "Please confirm with your MPIN instead."
    assert get_state_store().has_pending_transfer("alice")

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 3

    # 3. Existing typed-MPIN chat path STILL completes the transfer cleanly
    chat_ok = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": "en-IN"},
    )
    assert chat_ok.status_code == 200
    assert chat_ok.json()["pending_transfer"] is False
    assert chat_ok.json()["state"]["balances"]["savings"] == pytest.approx(9300.0)


def test_quick_transfer_face_face_plus_mpin_fallback_and_logging(client, monkeypatch, caplog):
    _set_user_balance("alice", 30000.0)
    token = _login_user(client)
    frame = _make_dummy_frame()
    _stub_verifier(monkeypatch, identity_passed=True, liveness_passed=True, reason="ok")

    # 1. Face only <= 5000
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bankvoiceai.payment_auth"):
        r_face = client.post(
            "/api/payments/transfer",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "username": "alice",
                "recipient_username": "bob",
                "amount": 1200,
                "source_account": "savings",
                "frames": [frame],
            },
        )
    assert r_face.status_code == 200
    assert r_face.json()["success"] is True
    logs = [rec.message for rec in caplog.records if "Payment approval" in rec.message]
    assert len(logs) == 1
    assert "user='alice'" in logs[0]
    assert "amount=1200.00" in logs[0]
    assert "channel=web" in logs[0]
    assert "required=face" in logs[0]
    assert "method=face" in logs[0]
    assert "identity=pass" in logs[0]
    assert "liveness=pass" in logs[0]
    assert "best_similarity=0.8200" in logs[0]
    assert "liveness_score=0.940" in logs[0]
    assert "rolling_total=0.00" in logs[0]
    assert "outcome=approved" in logs[0]
    assert "elapsed_ms=" in logs[0]

    # 2. Face + MPIN above 5000
    r_combo = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": 6000,
            "source_account": "savings",
            "frames": [frame],
            "mpin": "1111",
        },
    )
    assert r_combo.status_code == 200
    assert r_combo.json()["success"] is True
    assert "1111" not in caplog.text

    # 3. MPIN-only fallback above 5000 (no frames)
    r_mpin = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": 7000,
            "source_account": "savings",
            "mpin": "1111",
        },
    )
    assert r_mpin.status_code == 200
    assert r_mpin.json()["success"] is True

    # 4. Verify all 3 ledger debit rows recorded exact auth_method values
    with Session(engine) as session:
        debits = session.exec(
            select(TransactionTable)
            .where(TransactionTable.username == "alice", TransactionTable.type.ilike("debit"))
            .order_by(TransactionTable.id.asc())
        ).all()
        methods = [d.auth_method for d in debits[-3:]]
        assert methods == ["face", "face+mpin", "mpin"]


def test_payment_auth_constants_and_shared_verifier_no_side_effects(monkeypatch):
    monkeypatch.delenv("FACE_ONLY_MAX_PER_TX", raising=False)
    monkeypatch.delenv("FACE_ONLY_ROLLING_CAP", raising=False)
    monkeypatch.delenv("PENDING_TRANSFER_TTL_SECONDS", raising=False)
    assert payment_auth._load_positive_paise_env("FACE_ONLY_MAX_PER_TX", payment_auth.DEFAULT_FACE_ONLY_MAX_PER_TX_PAISE) == 500000
    assert payment_auth._load_positive_paise_env("FACE_ONLY_ROLLING_CAP", payment_auth.DEFAULT_FACE_ONLY_ROLLING_CAP_PAISE) == 1000000
    assert payment_auth._load_positive_int_env("PENDING_TRANSFER_TTL_SECONDS", payment_auth.DEFAULT_PENDING_TRANSFER_TTL_SECONDS) == 180

    monkeypatch.setenv("FACE_ONLY_MAX_PER_TX", "-5")
    with pytest.raises(ValueError, match="Invalid FACE_ONLY_MAX_PER_TX"):
        payment_auth._load_positive_paise_env("FACE_ONLY_MAX_PER_TX", payment_auth.DEFAULT_FACE_ONLY_MAX_PER_TX_PAISE)

    # verify_face_frames returns structured result without throwing HTTP errors or touching lockout counters
    import asyncio
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        res = asyncio.run(face_verification.verify_face_frames(session, alice, ["not-base64!!!"]))
        assert res.reason == "invalid_image"
        assert res.identity_passed is False
        assert res.liveness_passed is False
        assert "total_ms" in res.timings
        refreshed = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert refreshed.failed_face_attempts == 0


def test_quick_transfer_face_failures_return_403_and_keep_jwt_valid(client, monkeypatch):
    _set_user_balance("alice", 10000.0)
    token = _login_user(client)
    frame = _make_dummy_frame()

    cases = [
        (True, False, "liveness_failed", "face_not_verified", "Face not verified. Please look directly at the camera."),
        (False, False, "no_face_detected", "no_face", "No face detected. Please look directly at the camera."),
        (False, True, "identity_mismatch", "face_not_recognised", "Face not recognised."),
    ]
    for identity_ok, liveness_ok, reason, expected_code, expected_detail in cases:
        _stub_verifier(monkeypatch, identity_passed=identity_ok, liveness_passed=liveness_ok, reason=reason)
        r = client.post(
            "/api/payments/transfer",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "username": "alice",
                "recipient_username": "bob",
                "amount": 500,
                "source_account": "savings",
                "frames": [frame],
            },
        )
        assert r.status_code == 403
        assert r.json() == {"detail": expected_detail, "code": expected_code}
        assert client.get(
            "/api/state",
            params={"username": "alice"},
            headers={"Authorization": f"Bearer {token}"},
        ).status_code == 200


def test_pending_prompts_reason_and_cancel_endpoint(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    _set_user_balance("alice", 30000.0)
    token = _login_user(client)

    # 1. Face-only prompt + metadata
    chat_face = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 400 to bob", "language": "en-IN"},
    )
    assert chat_face.status_code == 200
    body_face = chat_face.json()
    assert body_face["pending_transfer"] is True
    assert body_face["required_approval"] == "face"
    assert body_face["reason"] is None
    assert body_face["rolling_total"] == 0.0
    assert body_face["face_only_max"] == 5000.0
    assert body_face["face_only_cap"] == 10000.0
    assert body_face["response"] == "Sending Rs 400 to Bob Jones. Look at the camera to approve, or say cancel."

    # 2. Cancel endpoint deletes pending transfer, appends to chat history, and prevents stale approve-face
    pid = body_face["pending_id"]
    wrong_cancel = client.post(
        "/api/transfers/cancel",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": "wrong-id"},
    )
    assert wrong_cancel.status_code == 404

    ok_cancel = client.post(
        "/api/transfers/cancel",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pid},
    )
    assert ok_cancel.status_code == 200
    assert ok_cancel.json()["success"] is True
    assert ok_cancel.json()["response"] == "Transfer cancelled."
    assert not get_state_store().has_pending_transfer("alice")
    assert get_state_store().get_chat_history("alice")[-1].content == "Transfer cancelled."

    after_cancel = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pid, "frames": [_make_dummy_frame()]},
    )
    assert after_cancel.status_code == 404

    # 3. Over per-tx limit -> face+mpin prompt includes MPIN + over_per_tx reason
    chat_over = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 6000 to bob", "language": "en-IN"},
    )
    body_over = chat_over.json()
    assert body_over["required_approval"] == "face+mpin"
    assert body_over["reason"] == "over_per_tx"
    assert (
        body_over["response"]
        == "Sending Rs 6,000 to Bob Jones. Enter your MPIN and look at the camera to approve, or say cancel. "
        "MPIN needed for payments above Rs 5,000."
    )
    client.post(
        "/api/transfers/cancel",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": body_over["pending_id"]},
    )

    # 4. Over rolling cap -> face+mpin prompt includes rolling total explanation (and Hindi/Marathi support)
    with Session(engine) as session:
        execute_transfer(session, "alice", "bob", 400000, "savings", "web", auth_method="face")
        execute_transfer(session, "alice", "bob", 400000, "savings", "web", auth_method="face")

    chat_cap = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 3000 to bob", "language": "en-IN"},
    )
    body_cap = chat_cap.json()
    assert body_cap["required_approval"] == "face+mpin"
    assert body_cap["reason"] == "over_rolling_cap"
    assert body_cap["rolling_total"] == 8000.0
    assert (
        "MPIN needed: you have used Rs 8,000 of your Rs 10,000 face-only limit in the last 24 hours."
        in body_cap["response"]
    )
    client.post(
        "/api/transfers/cancel",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": body_cap["pending_id"]},
    )

    chat_hi = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 400 to bob", "language": "hi-IN"},
    )
    assert "400" in chat_hi.json()["response"] and "Bob Jones" in chat_hi.json()["response"]
    assert "रद्द" in chat_hi.json()["response"]
    client.post(
        "/api/transfers/cancel",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": chat_hi.json()["pending_id"]},
    )
