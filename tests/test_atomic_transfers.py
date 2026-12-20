import datetime
import threading

import pytest
from sqlalchemy import text
from sqlmodel import Session, select

import transfers
from assistant import current_user_var, send_money
from database import engine
from models import TransactionTable, UserTable
from state_store import get_state_store
from transfers import InsufficientFundsError, TransferError, execute_transfer


def _login_alice(client) -> str:
    resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert resp.status_code == 200
    return resp.json()["token"]


def _run_concurrent_pair(fn):
    barrier = threading.Barrier(2)
    results = []
    errors = []
    lock = threading.Lock()

    def worker():
        with Session(engine) as s:
            barrier.wait(timeout=10)
            try:
                res = fn(s)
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
    return results, errors


def test_concurrent_transfers_prevent_double_spend_20_runs():
    for iteration in range(20):
        with Session(engine) as session:
            session.execute(text('DELETE FROM transaction WHERE username IN (\'alice\', \'bob\')'))
            alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
            bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
            alice.savings_balance = 1000.0
            bob.savings_balance = 3200.0
            session.add_all([alice, bob])
            session.commit()

        results, errors = _run_concurrent_pair(
            lambda s: execute_transfer(s, "alice", "bob", 800.0, "savings", "web", auth_method="mpin")
        )

        assert len(results) == 1, f"Iteration {iteration}: expected 1 success, got {results} (errors={errors})"
        assert len(errors) == 1, f"Iteration {iteration}: expected 1 failure, got {errors}"
        assert isinstance(errors[0], InsufficientFundsError)
        assert "insufficient funds" in str(errors[0]).lower()

        with Session(engine) as session:
            alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
            bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
            alice_debits = session.exec(
                select(TransactionTable).where(
                    TransactionTable.username == "alice",
                    TransactionTable.type.ilike("debit"),
                )
            ).all()
            assert alice.savings_balance == pytest.approx(200.0)
            assert bob.savings_balance == pytest.approx(4000.0)
            assert len(alice_debits) == 1
            assert alice_debits[0].amount == pytest.approx(800.0)


def test_concurrent_voice_daily_cap_race():
    today_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        alice.savings_balance = 30000.0
        bob.savings_balance = 3200.0
        tx1 = TransactionTable(
            username="alice",
            date=today_str,
            type="Debit",
            amount=10000.0,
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
        tx3 = TransactionTable(
            username="alice",
            date=today_str,
            type="Debit",
            amount=4000.0,
            description="Transfer to emma (via Voice)",
            category="Transfers",
            channel="Voice",
        )
        session.add_all([alice, bob, tx1, tx2, tx3])
        session.commit()

    results, errors = _run_concurrent_pair(
        lambda s: execute_transfer(s, "alice", "bob", 800.0, "savings", "voice", auth_method="mpin")
    )

    assert len(results) == 1, f"Expected 1 success, got {results} (errors={errors})"
    assert len(errors) == 1
    assert isinstance(errors[0], TransferError)
    assert "daily voice transfer limit" in str(errors[0]).lower()

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance == pytest.approx(29200.0)
        assert bob.savings_balance == pytest.approx(4000.0)


def test_rollback_when_recipient_credit_fails(monkeypatch):
    with Session(engine) as session:
        initial_tx_count = len(session.exec(select(TransactionTable)).all())

    def fail_credit(session, recipient_username, amount):
        raise RuntimeError("Simulated database failure during recipient credit")

    monkeypatch.setattr(transfers, "_credit_recipient", fail_credit)

    with Session(engine) as session:
        with pytest.raises(RuntimeError, match="Simulated database failure"):
            execute_transfer(session, "alice", "bob", 250.0, "savings", "web", auth_method="mpin")

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        final_tx_count = len(session.exec(select(TransactionTable)).all())
        assert alice.savings_balance == pytest.approx(5420.50)
        assert bob.savings_balance == pytest.approx(3200.00)
        assert final_tx_count == initial_tx_count


def test_form_and_chat_transfers_preserve_messages_and_ledger_format(client):
    token = _login_alice(client)

    # 1. Form transfer
    form_resp = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": 100.0,
            "source_account": "savings",
            "mpin": "1111",
        },
    )
    assert form_resp.status_code == 200
    assert form_resp.json() == {
        "success": True,
        "message": "Successfully transferred ₹100.00 to Bob Jones.",
    }

    # 2. Voice chat transfer
    current_user_var.set("alice")
    send_money(recipient="bob", amount=50.0, source_account="savings")
    assert get_state_store().has_pending_transfer("alice")

    chat_resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": "en-in"},
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["pending_transfer"] is False
    assert (
        chat_resp.json()["response"]
        == "MPIN verified successfully. Sent ₹50.00 to Bob Jones from your savings account. Your new savings balance is ₹5270.50."
    )

    with Session(engine) as session:
        txs = session.exec(
            select(TransactionTable).where(TransactionTable.username == "alice").order_by(TransactionTable.id.desc())
        ).all()
        voice_tx = txs[0]
        web_tx = txs[1]
        assert voice_tx.type == "Debit"
        assert voice_tx.channel == "Voice"
        assert voice_tx.category == "Transfers"
        assert voice_tx.description == "Transfer to Bob Jones (via Voice)"

        assert web_tx.type == "debit"
        assert web_tx.channel == "Web"
        assert web_tx.category == "Transfer"
        assert web_tx.description == "Transfer to Bob Jones"


def test_bidirectional_concurrent_transfers_no_deadlock_20_runs():
    for iteration in range(20):
        with Session(engine) as session:
            session.execute(text("DELETE FROM transaction WHERE username IN ('alice', 'bob')"))
            alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
            bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
            alice.savings_balance = 5000.0
            bob.savings_balance = 3000.0
            session.add_all([alice, bob])
            session.commit()

        initial_total = 5000.0 + 3000.0
        barrier = threading.Barrier(2)
        results = []
        errors = []
        lock = threading.Lock()

        def run_tx(sender_u: str, recip_u: str, amt: float):
            with Session(engine) as s:
                barrier.wait(timeout=10)
                try:
                    res = execute_transfer(s, sender_u, recip_u, amt, "savings", "web", auth_method="mpin")
                    with lock:
                        results.append(res)
                except Exception as exc:
                    with lock:
                        errors.append(exc)

        t1 = threading.Thread(target=run_tx, args=("alice", "bob", 400.0))
        t2 = threading.Thread(target=run_tx, args=("bob", "alice", 150.0))
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)
        assert not t1.is_alive() and not t2.is_alive()

        assert not errors, f"Iteration {iteration}: unexpected error/deadlock {errors}"
        assert len(results) == 2, f"Iteration {iteration}: expected 2 successes, got {results}"

        with Session(engine) as session:
            alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
            bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
            assert alice.savings_balance == pytest.approx(5000.0 - 400.0 + 150.0)
            assert bob.savings_balance == pytest.approx(3000.0 + 400.0 - 150.0)
            assert (alice.savings_balance + bob.savings_balance) == pytest.approx(initial_total)
