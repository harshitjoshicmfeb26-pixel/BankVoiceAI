import datetime
import os
import subprocess
import sys

import jwt
import pytest
from sqlmodel import Session, select

from assistant import current_user_var, send_money
from database import engine
from models import TransactionTable, UserTable
from state_store import get_state_store
from utils import JWT_ALGORITHM, JWT_SECRET, create_access_token


def _login_alice(client) -> str:
    resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    return data["token"]


def test_login_success_and_wrong_password(client):
    ok_resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert ok_resp.status_code == 200
    ok_data = ok_resp.json()
    assert ok_data["success"] is True
    assert ok_data["username"] == "alice"
    assert isinstance(ok_data["token"], str) and len(ok_data["token"]) > 0

    bad_resp = client.post("/api/login", json={"username": "alice", "password": "wrongpassword"})
    assert bad_resp.status_code == 401


def test_state_requires_auth_token(client):
    resp = client.get("/api/state", params={"username": "alice"})
    assert resp.status_code == 401


def test_direct_transfer_correct_mpin_moves_funds(client):
    token = _login_alice(client)
    amount = 250.0

    resp = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": amount,
            "source_account": "savings",
            "mpin": "1111",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["success"] is True

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance == pytest.approx(5420.50 - amount)
        assert bob.savings_balance == pytest.approx(3200.00 + amount)


def test_direct_transfer_wrong_mpin_does_not_move_funds(client):
    token = _login_alice(client)

    resp = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": 250.0,
            "source_account": "savings",
            "mpin": "9999",
        },
    )
    assert resp.status_code == 400
    assert "Incorrect MPIN" in resp.json()["detail"]

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance == pytest.approx(5420.50)
        assert bob.savings_balance == pytest.approx(3200.00)


def test_voice_per_transaction_cap():
    current_user_var.set("alice")

    res_blocked = send_money(recipient="bob", amount=15000.0, source_account="savings")
    assert "strictly capped at ₹10,000.00" in res_blocked
    assert not get_state_store().has_pending_transfer("alice")

    res_allowed = send_money(recipient="bob", amount=500.0, source_account="savings")
    pending = get_state_store().get_pending_transfer("alice")
    assert pending is not None
    assert pending["amount"] == 500.0
    assert "confirm" in res_allowed.lower() or "mpin" in res_allowed.lower()


def test_voice_daily_cumulative_cap():
    current_user_var.set("alice")

    with Session(engine) as session:
        today_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        tx1 = TransactionTable(
            username="alice",
            date=today_str,
            type="Debit",
            amount=12000.0,
            description="Transfer to charlie (via Voice)",
            category="Transfers",
            channel="Voice",
        )
        tx2 = TransactionTable(
            username="alice",
            date=today_str,
            type="Debit",
            amount=10000.0,
            description="Transfer to david (via Voice)",
            category="Transfers",
            channel="Voice",
        )
        session.add_all([tx1, tx2])
        session.commit()

    res_blocked = send_money(recipient="bob", amount=5000.0, source_account="savings")
    assert "Daily voice transfer limit of ₹25,000.00 would be exceeded" in res_blocked
    assert "₹22,000.00" in res_blocked
    assert "₹3,000.00" in res_blocked

    res_ok = send_money(recipient="bob", amount=500.0, source_account="savings")
    pending = get_state_store().get_pending_transfer("alice")
    assert pending is not None
    assert pending["amount"] == 500.0


def test_voice_mpin_execution_gate_blocks_over_cap(client):
    token = _login_alice(client)

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.savings_balance = 20000.0
        session.add(alice)
        session.commit()

    # Simulate an over-cap pending transfer reaching the MPIN execution gate
    get_state_store().set_pending_transfer(
        "alice",
        {
            "recipient_username": "bob",
            "recipient_name": "Bob Jones",
            "amount": 15000.0,
            "source_account": "savings",
        },
    )

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": "en-in"},
    )
    assert resp.status_code == 200
    assert "10,000" in resp.json()["response"]

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance == pytest.approx(20000.0)
        assert bob.savings_balance == pytest.approx(3200.00)


def test_jwt_secret_loader_resiliency():
    token = create_access_token("alice")
    decoded = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    assert decoded["sub"] == "alice"

    # Verify SECRET_KEY fallback works in an isolated process without JWT_SECRET
    env = os.environ.copy()
    env.pop("JWT_SECRET", None)
    env["SECRET_KEY"] = "fallback-secret-key-for-resiliency-test-0123456789"
    proc = subprocess.run(
        [sys.executable, "-c", "import utils; t=utils.create_access_token('alice'); print(t)"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert len(proc.stdout.strip()) > 0


def _start_pending_alice_to_bob(amount: float = 100.0) -> None:
    current_user_var.set("alice")
    init_msg = send_money(recipient="bob", amount=amount, source_account="savings")
    if not get_state_store().has_pending_transfer("alice"):
        raise RuntimeError(f"precondition failed: expected pending transfer, got: {init_msg}")


def test_voice_transfer_mpin_not_stored_in_chat_history(client):
    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    # Confirm transfer with MPIN through /api/chat
    confirm_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": "en-in"},
    )
    if confirm_resp.status_code != 200:
        raise RuntimeError(f"precondition failed: expected 200, got {confirm_resp.status_code}")
    if confirm_resp.json().get("pending_transfer") is not False:
        raise RuntimeError(f"precondition failed: expected pending_transfer=False, got {confirm_resp.json()}")

    history_contents = [str(msg.content) for msg in get_state_store().get_chat_history("alice")]
    assert all("1111" not in text for text in history_contents), (
        f"MPIN leaked into chat_histories: {history_contents}"
    )
    assert "[MPIN entered]" in history_contents


def test_voice_transfer_wrong_mpin_not_stored_in_chat_history(client):
    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "9999", "language": "en-in"},
    )
    assert resp.status_code == 200
    assert resp.json()["pending_transfer"] is True

    history_contents = [str(msg.content) for msg in get_state_store().get_chat_history("alice")]
    assert all("9999" not in text for text in history_contents)
    assert "[MPIN entered]" in history_contents


def test_voice_transfer_spoken_mpin_words_not_stored_in_chat_history(client):
    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "one one one one", "language": "en-in"},
    )
    assert resp.status_code == 200
    assert resp.json()["pending_transfer"] is False

    history_contents = [str(msg.content) for msg in get_state_store().get_chat_history("alice")]
    assert all("one one one one" not in text.lower() for text in history_contents)
    assert all("1111" not in text for text in history_contents)
    assert "[MPIN entered]" in history_contents


def test_non_pin_message_while_transfer_pending_is_stored_normally(client):
    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "what is this", "language": "en-in"},
    )
    assert resp.status_code == 200
    assert resp.json()["pending_transfer"] is True

    history_contents = [str(msg.content) for msg in get_state_store().get_chat_history("alice")]
    assert "what is this" in history_contents
    assert "[MPIN entered]" not in history_contents


def test_voice_transfer_confirmation_reply_kept_in_chat_history(client):
    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    confirm_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": "en-in"},
    )
    assert confirm_resp.status_code == 200
    reply = confirm_resp.json()["response"]

    history_contents = [str(msg.content) for msg in get_state_store().get_chat_history("alice")]
    assert reply in history_contents
    assert "Sent ₹100.00 to Bob Jones" in reply
