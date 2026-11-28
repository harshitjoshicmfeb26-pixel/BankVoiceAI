import datetime
import os
import subprocess
import sys

import jwt
import pytest
from sqlmodel import Session, select

from assistant import chat_histories, current_user_var, pending_transfers, send_money
from database import engine
from models import TransactionTable, UserTable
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
    assert "alice" not in pending_transfers

    res_allowed = send_money(recipient="bob", amount=500.0, source_account="savings")
    assert "alice" in pending_transfers
    assert pending_transfers["alice"]["amount"] == 500.0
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
    assert "alice" in pending_transfers
    assert pending_transfers["alice"]["amount"] == 500.0


def test_voice_mpin_execution_gate_blocks_over_cap(client):
    token = _login_alice(client)

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.savings_balance = 20000.0
        session.add(alice)
        session.commit()

    # Simulate an over-cap pending transfer reaching the MPIN execution gate
    pending_transfers["alice"] = {
        "recipient_username": "bob",
        "recipient_name": "Bob Jones",
        "amount": 15000.0,
        "source_account": "savings",
    }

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


@pytest.mark.xfail(reason="Fix #1 in phase 1", raises=AssertionError, strict=True)
def test_voice_transfer_mpin_not_stored_in_chat_history(client):
    token = _login_alice(client)

    # Initiate voice transfer via send_money tool (avoids offline simulation sim_agent UnboundLocalError)
    current_user_var.set("alice")
    init_msg = send_money(recipient="bob", amount=100.0, source_account="savings")
    if "alice" not in pending_transfers:
        raise RuntimeError(f"precondition failed: expected pending transfer, got: {init_msg}")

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

    # Desired post-fix behaviour: MPIN must NOT remain in chat_histories for alice
    history_contents = [str(msg.content) for msg in chat_histories.get("alice", [])]
    assert all("1111" not in text for text in history_contents), (
        f"MPIN leaked into chat_histories: {history_contents}"
    )
