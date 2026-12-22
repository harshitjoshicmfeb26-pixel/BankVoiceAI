from decimal import Decimal
import json
import time

import fakeredis
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool
from sqlmodel import Session, select

import money
import routers.chat as chat_router
from assistant import current_user_var, send_money
from database import engine
from models import UserTable
from scripts.migrate_7a_paise import migrate_paise
from state_store import InMemoryStateStore, RedisStateStore, get_state_store
from transfers import (
    MAX_VOICE_DAILY_LIMIT_PAISE,
    MAX_VOICE_PER_TX_PAISE,
    FaceApprovalNotAllowed,
    TransferError,
    execute_transfer,
)
import payment_auth


def _login_alice(client) -> str:
    resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert resp.status_code == 200
    return resp.json()["token"]


# ---------------------------------------------------------------------------
# 1. money.py unit tests
# ---------------------------------------------------------------------------

def test_to_paise_valid_inputs_and_exactness():
    assert money.to_paise(0.1) == 10
    assert money.to_paise(0.2) == 20
    assert money.to_paise("0.10") + money.to_paise("0.20") == 30
    assert money.paise_to_rupees_decimal(30) == Decimal("0.30")

    assert money.to_paise(1234.56) == 123456
    assert money.to_paise("1,234.50") == 123450
    assert money.to_paise("₹200.50") == 20050
    assert money.to_paise("Rs. 99.95") == 9995
    assert money.to_paise(Decimal("5000.01")) == 500001
    assert money.to_paise(500) == 50000
    assert isinstance(money.to_paise(500), int)

    assert money.to_paise("0.00", allow_zero=True) == 0
    assert money.to_paise(0, allow_zero=True) == 0
    assert money.to_paise("-12.34", allow_negative=True) == -1234


@pytest.mark.parametrize(
    "bad_val",
    [
        100.005,
        "100.005",
        Decimal("1.999"),
        float("nan"),
        "NaN",
        float("inf"),
        float("-inf"),
        "inf",
        "-inf",
        -1,
        -0.01,
        "-0.01",
        0,
        0.0,
        "0.00",
        "",
        "   ",
        "abc",
        None,
        True,
        False,
    ],
)
def test_to_paise_rejects_invalid_values(bad_val):
    with pytest.raises(ValueError):
        money.to_paise(bad_val)


def test_paise_formatting_and_decimal_conversion():
    assert money.paise_to_rupees_decimal(0) == Decimal("0.00")
    assert money.paise_to_rupees_decimal(20050) == Decimal("200.50")
    assert money.paise_to_rupees_decimal(123456) == Decimal("1234.56")

    assert money.paise_to_rupees_str(0) == "₹0.00"
    assert money.paise_to_rupees_str(20050) == "₹200.50"
    assert money.paise_to_rupees_str(123450) == "₹1,234.50"
    assert money.paise_to_rupees_str(10000000) == "₹1,00,000.00"
    assert money.paise_to_rupees_str(10000000, grouping=False) == "₹100000.00"
    assert money.paise_to_rupees_str(500000, symbol="", grouping=True, strip_whole_decimals=True) == "5,000"
    assert money.paise_to_rupees_str(500050, symbol="", grouping=True, strip_whole_decimals=True) == "5,000.50"
    assert money.paise_to_rupees_str(-1234) == "-₹12.34"

    with pytest.raises(TypeError):
        money.paise_to_rupees_decimal(12.34)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        money.paise_to_rupees_str(True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Exact arithmetic across 1,000 micro-transfers
# ---------------------------------------------------------------------------

def test_thousand_one_paisa_transfers_have_zero_drift():
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        alice.savings_balance_paise = 10000  # ₹100.00
        bob.savings_balance_paise = 0        # ₹0.00
        session.add_all([alice, bob])
        session.commit()

    with Session(engine) as session:
        for _ in range(1000):
            res = execute_transfer(
                session=session,
                sender_username="alice",
                recipient_username="bob",
                amount_paise=1,
                source_account="savings",
                channel="web",
                auth_method="mpin",
            )
        assert res["new_balance_paise"] == 9000

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance_paise == 9000
        assert bob.savings_balance_paise == 1000


# ---------------------------------------------------------------------------
# 3. Exact 1-paisa boundary checks
# ---------------------------------------------------------------------------

def test_exact_paise_boundaries_for_face_rolling_voice_and_imps(client):
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.savings_balance_paise = 100_000_000  # ₹10,00,000.00
        session.add(alice)
        session.commit()

        # Face per-tx boundary: ₹5,000.00 (500000) vs ₹5,000.01 (500001)
        eval_5000 = payment_auth.evaluate_approval(session, "alice", 500_000)
        eval_5000_01 = payment_auth.evaluate_approval(session, "alice", 500_001)
        assert eval_5000["required"] == "face"
        assert eval_5000_01["required"] == "face+mpin"
        assert eval_5000_01["reason"] == "over_per_tx"

        # Rolling cap boundary: use 400000 + 400000 = 800000; remaining = 200000
        execute_transfer(session, "alice", "bob", 400_000, "savings", "web", auth_method="face")
        execute_transfer(session, "alice", "bob", 400_000, "savings", "web", auth_method="face")

        eval_exact_rem = payment_auth.evaluate_approval(session, "alice", 200_000)
        eval_one_paisa_over = payment_auth.evaluate_approval(session, "alice", 200_001)
        assert eval_exact_rem["required"] == "face"
        assert eval_one_paisa_over["required"] == "face+mpin"
        assert eval_one_paisa_over["reason"] == "over_rolling_cap"

        with pytest.raises(FaceApprovalNotAllowed):
            execute_transfer(session, "alice", "bob", 200_001, "savings", "web", auth_method="face")

        # Hitting exact 10,000.00 cap succeeds, then 1 paisa (₹0.01) face-only fails
        execute_transfer(session, "alice", "bob", 200_000, "savings", "web", auth_method="face")
        with pytest.raises(FaceApprovalNotAllowed):
            execute_transfer(session, "alice", "bob", 1, "savings", "web", auth_method="face")

        # Voice limits: ₹10,000.00 allowed vs ₹10,000.01 rejected; daily ₹25,000.00 allowed vs +1 paisa rejected
        execute_transfer(session, "alice", "bob", MAX_VOICE_PER_TX_PAISE, "savings", "voice", auth_method="mpin")
        with pytest.raises(TransferError, match="₹10,000"):
            execute_transfer(session, "alice", "bob", MAX_VOICE_PER_TX_PAISE + 1, "savings", "voice", auth_method="mpin")

        execute_transfer(session, "alice", "bob", MAX_VOICE_PER_TX_PAISE, "savings", "voice", auth_method="mpin")
        # Voice spent today is now 2,000,000 paise (plus 1,000,000 web debits don't count toward voice cap)
        remaining_voice = MAX_VOICE_DAILY_LIMIT_PAISE - 2 * MAX_VOICE_PER_TX_PAISE  # 500,000 paise
        execute_transfer(session, "alice", "bob", remaining_voice, "savings", "voice", auth_method="mpin")
        with pytest.raises(TransferError, match="Daily voice transfer limit"):
            execute_transfer(session, "alice", "bob", 1, "savings", "voice", auth_method="mpin")

    # IMPS per-tx boundary via HTTP: 200000.00 allowed vs 200000.01 rejected
    token = _login_alice(client)
    over_imps = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": "200000.01",
            "source_account": "savings",
            "mpin": "1111",
        },
    )
    assert over_imps.status_code == 400
    assert "per-transaction limit" in over_imps.json()["detail"]

    ok_imps = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": "200000.00",
            "source_account": "savings",
            "mpin": "1111",
        },
    )
    assert ok_imps.status_code == 200
    assert "200000.00" in ok_imps.json()["message"]


# ---------------------------------------------------------------------------
# 4. API & chat rejections for fractional paise, NaN, inf, <= 0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_amount", ["100.005", 100.005, "NaN", "inf", "-5", "0", 0])
def test_api_rejects_invalid_money_amounts_with_400(client, bad_amount):
    token = _login_alice(client)

    pay_resp = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": bad_amount,
            "source_account": "savings",
            "mpin": "1111",
        },
    )
    assert pay_resp.status_code == 400

    req_resp = client.get(
        "/api/payments/approval-requirements",
        params={"amount": str(bad_amount)},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert req_resp.status_code == 400


@pytest.mark.parametrize("bad_init", ["100.005", "-10", "inf", "NaN"])
def test_register_rejects_invalid_initial_balances(client, bad_init):
    resp = client.post(
        "/api/register",
        json={
            "username": "badmoneyuser",
            "password": "maple-river-849",
            "name": "Bad Money User",
            "voice_passphrase": "my voice phrase",
            "mpin": "4825",
            "initial_savings": bad_init,
            "initial_checking": "0.00",
            "security_question": "Pet?",
            "security_answer": "Rex",
        },
    )
    assert resp.status_code == 400


def test_simulation_chat_rejects_half_paisa_without_pending_transfer(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    token = _login_alice(client)
    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 100.005 to bob", "language": "en-in"},
    )
    assert resp.status_code == 200
    assert resp.json()["pending_transfer"] is False
    assert not get_state_store().has_pending_transfer("alice")


# ---------------------------------------------------------------------------
# 5. Idempotent PostgreSQL migration test on temporary legacy schema
# ---------------------------------------------------------------------------

def test_postgresql_paise_migration_exact_conversion_and_idempotency():
    schema_name = "test_mig_7a_paise"
    url_str = engine.url.render_as_string(hide_password=False)
    schema_engine = create_engine(
        url_str,
        connect_args={"options": f"-csearch_path={schema_name}"},
        poolclass=NullPool,
    )

    try:
        with engine.begin() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema_name} CASCADE"))
            conn.execute(text(f"CREATE SCHEMA {schema_name}"))

        with schema_engine.begin() as conn:
            conn.execute(
                text(
                    """
                    CREATE TABLE "user" (
                        username VARCHAR PRIMARY KEY,
                        savings_balance DOUBLE PRECISION NOT NULL,
                        checking_balance DOUBLE PRECISION NOT NULL
                    );
                    CREATE TABLE transaction (
                        id SERIAL PRIMARY KEY,
                        username VARCHAR NOT NULL,
                        amount DOUBLE PRECISION NOT NULL
                    );
                    CREATE TABLE fixed_deposit (
                        id VARCHAR PRIMARY KEY,
                        username VARCHAR NOT NULL,
                        principal_amount DOUBLE PRECISION NOT NULL
                    );
                    INSERT INTO "user" (username, savings_balance, checking_balance)
                    VALUES ('u1', 1234.56, 0.1), ('u2', 0.0, 99999.99);
                    INSERT INTO transaction (username, amount)
                    VALUES ('u1', 0.1), ('u1', 1234.56), ('u2', 99999.99);
                    INSERT INTO fixed_deposit (id, username, principal_amount)
                    VALUES ('FD-1', 'u1', 1234.56), ('FD-2', 'u2', 99999.99);
                    """
                )
            )

        first_summary = migrate_paise(schema_engine)
        assert first_summary["user.savings_balance_paise"]["status"] == "migrated"
        assert first_summary["user.savings_balance_paise"]["after_total_paise"] == 123456
        assert first_summary["user.checking_balance_paise"]["after_total_paise"] == 10000009
        assert first_summary["transaction.amount_paise"]["after_total_paise"] == 10 + 123456 + 9999999
        assert first_summary["fixed_deposit.principal_amount_paise"]["after_total_paise"] == 123456 + 9999999

        with schema_engine.connect() as conn:
            u1_sav, u1_chk = conn.execute(
                text('SELECT savings_balance_paise, checking_balance_paise FROM "user" WHERE username = \'u1\'')
            ).one()
            u2_sav, u2_chk = conn.execute(
                text('SELECT savings_balance_paise, checking_balance_paise FROM "user" WHERE username = \'u2\'')
            ).one()
            assert (u1_sav, u1_chk) == (123456, 10)
            assert (u2_sav, u2_chk) == (0, 9999999)

            tx_amts = conn.execute(text("SELECT amount_paise FROM transaction ORDER BY id ASC")).scalars().all()
            assert tx_amts == [10, 123456, 9999999]

            # Old float columns dropped
            cols = conn.execute(
                text(
                    "SELECT table_name, column_name, data_type FROM information_schema.columns "
                    "WHERE table_schema = :s"
                ),
                {"s": schema_name},
            ).all()
            col_types = {(t, c): dt for t, c, dt in cols}
            assert ("user", "savings_balance") not in col_types
            assert ("transaction", "amount") not in col_types
            assert ("fixed_deposit", "principal_amount") not in col_types
            assert col_types[("user", "savings_balance_paise")] == "bigint"
            assert col_types[("transaction", "amount_paise")] == "bigint"
            assert col_types[("fixed_deposit", "principal_amount_paise")] == "bigint"

        # Second run is a clean idempotent no-op
        second_summary = migrate_paise(schema_engine)
        assert all(v["status"] == "already_migrated" for v in second_summary.values())
    finally:
        schema_engine.dispose()
        with engine.begin() as conn:
            conn.execute(text(f"DROP SCHEMA IF EXISTS {schema_name} CASCADE"))


# ---------------------------------------------------------------------------
# 6. Pending transfer int paise round-trip & legacy float entry invalidation
# ---------------------------------------------------------------------------

def test_pending_transfer_paise_round_trip_and_legacy_float_invalidation():
    server = fakeredis.FakeServer()
    redis_client = fakeredis.FakeRedis(server=server, decode_responses=True)
    stores = [InMemoryStateStore(), RedisStateStore(redis_client)]

    for store in stores:
        store.set_pending_transfer(
            "alice",
            {"pending_id": "pid-int", "amount_paise": 20050, "face_failures": 0},
            ttl_seconds=60,
        )
        loaded = store.get_pending_transfer("alice")
        assert loaded is not None
        assert type(loaded["amount_paise"]) is int
        assert loaded["amount_paise"] == 20050

        claimed = store.claim_pending_transfer("alice", "pid-int")
        assert claimed is not None and claimed["amount_paise"] == 20050

    # Inject a pre-7A legacy float pending entry directly and verify it is ignored and deleted
    mem_store = stores[0]
    mem_store._pending["bob"] = ({"pending_id": "legacy-1", "amount": 200.5}, time.monotonic() + 60)
    assert mem_store.get_pending_transfer("bob") is None
    assert "bob" not in mem_store._pending

    redis_store = stores[1]
    redis_client.set("nidhivani:pending:bob", json.dumps({"pending_id": "legacy-1", "amount": 200.5}), ex=60)
    assert redis_store.get_pending_transfer("bob") is None
    assert redis_client.get("nidhivani:pending:bob") is None
