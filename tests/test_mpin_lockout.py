import datetime

import pytest
from sqlmodel import Session, select

from assistant import current_user_var, send_money
from database import engine
from models import UserTable
from state_store import get_state_store


def _login_alice(client) -> str:
    resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    return data["token"]


def _form_transfer(client, token: str, mpin: str, amount: float = 100.0):
    return client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": amount,
            "source_account": "savings",
            "mpin": mpin,
        },
    )


def _start_pending_alice_to_bob(amount: float = 100.0) -> None:
    current_user_var.set("alice")
    msg = send_money(recipient="bob", amount=amount, source_account="savings")
    assert get_state_store().has_pending_transfer("alice"), f"Expected pending transfer, got: {msg}"


def test_form_path_lockout_and_blocks_correct_mpin(client):
    token = _login_alice(client)

    for _ in range(4):
        resp = _form_transfer(client, token, mpin="9999", amount=100.0)
        assert resp.status_code == 400

    # 5th wrong MPIN triggers lockout (HTTP 423)
    lock_resp = _form_transfer(client, token, mpin="9999", amount=100.0)
    assert lock_resp.status_code == 423
    assert "locked" in lock_resp.json()["detail"].lower()

    # Subsequent attempt with CORRECT MPIN is still rejected with 423 and moves no money
    correct_while_locked = _form_transfer(client, token, mpin="1111", amount=100.0)
    assert correct_while_locked.status_code == 423

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance == pytest.approx(5420.50)
        assert bob.savings_balance == pytest.approx(3200.00)


def test_shared_counter_across_chat_and_form_paths(client):
    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    # 2 wrong MPINs via /api/chat
    for _ in range(2):
        chat_resp = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"username": "alice", "message": "9999", "language": "en-in"},
        )
        assert chat_resp.status_code == 200
        assert chat_resp.json()["pending_transfer"] is True

    # Ensure MPIN was still redacted on failed chat attempts
    history_contents = [str(m.content) for m in get_state_store().get_chat_history("alice")]
    assert all("9999" not in txt for txt in history_contents)
    assert "[MPIN entered]" in history_contents

    # 2 more wrong MPINs via form (total 4) -> 400
    for _ in range(2):
        assert _form_transfer(client, token, mpin="9999").status_code == 400

    # 5th total failure via form -> 423
    assert _form_transfer(client, token, mpin="9999").status_code == 423

    # Any pre-existing pending chat transfer is cancelled & returns mpin_locked while preserving redaction
    locked_chat_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": "en-in"},
    )
    assert locked_chat_resp.status_code == 200
    assert locked_chat_resp.json()["pending_transfer"] is False
    assert "locked" in locked_chat_resp.json()["response"].lower()
    assert not get_state_store().has_pending_transfer("alice")

    history_after = [str(m.content) for m in get_state_store().get_chat_history("alice")]
    assert all("1111" not in txt for txt in history_after)


def test_correct_mpin_resets_failure_counter(client):
    token = _login_alice(client)

    # 2 wrong attempts
    assert _form_transfer(client, token, mpin="9999").status_code == 400
    assert _form_transfer(client, token, mpin="9999").status_code == 400

    # Correct MPIN resets counter
    ok_resp = _form_transfer(client, token, mpin="1111", amount=50.0)
    assert ok_resp.status_code == 200

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_mpin_attempts == 0
        assert alice.mpin_locked_until is None

    # 4 more wrong attempts must NOT lock; the 5th must lock
    for _ in range(4):
        assert _form_transfer(client, token, mpin="9999").status_code == 400
    assert _form_transfer(client, token, mpin="9999").status_code == 423


def test_lock_expiry_restores_transfers_and_resets_counter(client):
    token = _login_alice(client)

    for _ in range(4):
        assert _form_transfer(client, token, mpin="9999").status_code == 400
    assert _form_transfer(client, token, mpin="9999").status_code == 423

    # Move mpin_locked_until into the past directly in DB
    past_iso = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)).isoformat()
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.mpin_locked_until = past_iso
        session.add(alice)
        session.commit()

    ok_resp = _form_transfer(client, token, mpin="1111", amount=100.0)
    assert ok_resp.status_code == 200

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance == pytest.approx(5320.50)
        assert bob.savings_balance == pytest.approx(3300.00)
        assert alice.failed_mpin_attempts == 0
        assert alice.mpin_locked_until is None


def test_send_money_refuses_new_pending_transfer_while_locked(client):
    token = _login_alice(client)

    for _ in range(4):
        assert _form_transfer(client, token, mpin="9999").status_code == 400
    assert _form_transfer(client, token, mpin="9999").status_code == 423

    current_user_var.set("alice")
    res = send_money(recipient="bob", amount=100.0, source_account="savings")
    assert not get_state_store().has_pending_transfer("alice")
    assert "locked" in res.lower()


def test_relogin_does_not_reset_mpin_failure_counter(client):
    token1 = _login_alice(client)

    assert _form_transfer(client, token1, mpin="9999").status_code == 400
    assert _form_transfer(client, token1, mpin="9999").status_code == 400

    # Re-login (new JWT + clears chat_histories) must NOT reset DB failure counter
    token2 = _login_alice(client)

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_mpin_attempts == 2

    # Only 3 more failures needed to lock (not 5)
    assert _form_transfer(client, token2, mpin="9999").status_code == 400
    assert _form_transfer(client, token2, mpin="9999").status_code == 400
    assert _form_transfer(client, token2, mpin="9999").status_code == 423


def test_user_can_login_and_read_state_while_locked(client):
    token1 = _login_alice(client)

    for _ in range(4):
        assert _form_transfer(client, token1, mpin="9999").status_code == 400
    assert _form_transfer(client, token1, mpin="9999").status_code == 423

    token2 = _login_alice(client)
    state_resp = client.get(
        "/api/state",
        params={"username": "alice"},
        headers={"Authorization": f"Bearer {token2}"},
    )
    assert state_resp.status_code == 200
    assert state_resp.json()["balances"]["savings"] == pytest.approx(5420.50)


def test_reset_face_five_wrong_mpins_lock_account_and_block_transfer(client):
    token = _login_alice(client)

    for _ in range(4):
        resp = client.post(
            "/api/settings/reset-face",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "username": "alice",
                "security_answer": "Spot",
                "mpin": "9999",
                "face_image_base64": "ZmFrZQ==",
            },
        )
        assert resp.status_code == 400
        assert "Incorrect MPIN" in resp.json()["detail"]

    lock_resp = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "9999",
            "face_image_base64": "ZmFrZQ==",
        },
    )
    assert lock_resp.status_code == 423

    # Transfer with the CORRECT MPIN is now blocked with 423
    transfer_resp = _form_transfer(client, token, mpin="1111", amount=100.0)
    assert transfer_resp.status_code == 423

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.face_image is None
        assert alice.savings_balance == pytest.approx(5420.50)


def test_reset_voice_and_transfer_form_share_lockout_counter(client):
    token = _login_alice(client)

    # 2 wrong MPINs on /api/settings/reset-voice
    for _ in range(2):
        resp = client.post(
            "/api/settings/reset-voice",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "username": "alice",
                "security_answer": "Spot",
                "mpin": "9999",
                "new_voice_phrase": "new voice phrase",
            },
        )
        assert resp.status_code == 400

    # 2 wrong MPINs on /api/payments/transfer (4 total)
    for _ in range(2):
        assert _form_transfer(client, token, mpin="9999").status_code == 400

    # 5th failure on /api/settings/reset-voice locks the account (423)
    lock_resp = client.post(
        "/api/settings/reset-voice",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "9999",
            "new_voice_phrase": "new voice phrase",
        },
    )
    assert lock_resp.status_code == 423
    assert _form_transfer(client, token, mpin="1111").status_code == 423

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.voice_passphrase == "my voice is my secure password"


def test_reset_voice_correct_mpin_rejected_while_locked(client):
    token = _login_alice(client)

    for _ in range(4):
        assert _form_transfer(client, token, mpin="9999").status_code == 400
    assert _form_transfer(client, token, mpin="9999").status_code == 423

    # Even with correct security_answer and correct MPIN, reset-voice must return 423 and change nothing
    resp = client.post(
        "/api/settings/reset-voice",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "new_voice_phrase": "hijacked phrase",
        },
    )
    assert resp.status_code == 423

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.voice_passphrase == "my voice is my secure password"
