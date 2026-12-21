import logging
import threading
import time

import fakeredis
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlmodel import Session, select

import face_verification
import routers.chat as chat_router
import state_store
from database import engine
from face_verification import FaceVerificationResult
from models import UserTable
from state_store import (
    CHAT_HISTORY_MAX_MESSAGES,
    InMemoryStateStore,
    RedisStateStore,
    create_state_store,
    get_state_store,
    set_state_store,
)


def _make_store(kind: str):
    if kind == "memory":
        return InMemoryStateStore(), None
    server = fakeredis.FakeServer()
    client = fakeredis.FakeRedis(server=server, decode_responses=True)
    return RedisStateStore(client), server


@pytest.mark.parametrize("backend", ["memory", "fakeredis"])
def test_pending_transfer_ttl_expiry_and_redis_prefix(backend):
    store, _ = _make_store(backend)
    store.set_pending_transfer(
        "Alice",
        {"pending_id": "pid-ttl", "amount_paise": 25000, "face_failures": 0},
        ttl_seconds=1,
    )
    assert store.get_pending_transfer("alice")["amount_paise"] == 25000
    if backend == "fakeredis":
        keys = store.client.keys("*")
        assert keys and all(k.startswith("nidhivani:") for k in keys)

    time.sleep(1.15)
    assert store.get_pending_transfer("alice") is None


@pytest.mark.parametrize("backend", ["memory", "fakeredis"])
def test_chat_history_50_message_cap_ttl_and_serialization_round_trip(backend):
    store, _ = _make_store(backend)

    # 1. Serialization round trip across Human, AI (with tool_calls), and Tool messages
    rich_msgs = [
        HumanMessage(content="check balance"),
        AIMessage(
            content="",
            tool_calls=[{"name": "get_balance", "args": {}, "id": "call_1", "type": "tool_call"}],
        ),
        ToolMessage(content="<tool_data source=\"get_balance\">5420.50</tool_data>", tool_call_id="call_1", name="get_balance"),
        AIMessage(content="Your balance is 5420.50."),
    ]
    store.replace_chat_history("alice", rich_msgs, ttl_seconds=2)
    restored = store.get_chat_history("alice")
    assert len(restored) == 4
    assert isinstance(restored[0], HumanMessage) and restored[0].content == "check balance"
    assert isinstance(restored[1], AIMessage) and restored[1].tool_calls[0]["id"] == "call_1"
    assert isinstance(restored[2], ToolMessage) and restored[2].tool_call_id == "call_1"
    assert isinstance(restored[3], AIMessage) and restored[3].content == "Your balance is 5420.50."

    # 2. TTL refresh on write + expiry after inactivity
    time.sleep(1.1)
    store.append_chat_messages("alice", HumanMessage(content="still active"), ttl_seconds=2)
    time.sleep(1.1)
    # 2.2s since first write, but only 1.1s since last write -> still alive
    assert len(store.get_chat_history("alice")) == 5
    time.sleep(1.1)
    assert store.get_chat_history("alice") == []

    # 3. 50-message cap keeps the newest 50 messages
    assert CHAT_HISTORY_MAX_MESSAGES == 50
    for idx in range(60):
        store.append_chat_messages("alice", HumanMessage(content=f"msg-{idx}"))
    capped = store.get_chat_history("alice")
    assert len(capped) == 50
    assert capped[0].content == "msg-10"
    assert capped[-1].content == "msg-59"


@pytest.mark.parametrize("backend", ["memory", "fakeredis"])
def test_atomic_claim_concurrent_and_id_mismatch(backend):
    store, server = _make_store(backend)
    store.set_pending_transfer(
        "alice",
        {"pending_id": "pid-race", "amount_paise": 50000, "face_failures": 0},
        ttl_seconds=60,
    )

    # Mismatched pending_id does NOT claim or delete
    assert store.claim_pending_transfer("alice", "wrong-id") is None
    assert store.has_pending_transfer("alice")

    # Concurrent claims: exactly one succeeds
    barrier = threading.Barrier(2)
    claimed_results = []
    lock = threading.Lock()

    def worker():
        worker_store = store if backend == "memory" else RedisStateStore(
            fakeredis.FakeRedis(server=server, decode_responses=True)
        )
        barrier.wait(timeout=5)
        res = worker_store.claim_pending_transfer("alice", "pid-race")
        with lock:
            claimed_results.append(res)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    winners = [r for r in claimed_results if r is not None]
    losers = [r for r in claimed_results if r is None]
    assert len(winners) == 1
    assert len(losers) == 1
    assert winners[0]["amount_paise"] == 50000
    assert not store.has_pending_transfer("alice")


@pytest.mark.parametrize("backend", ["memory", "fakeredis"])
def test_face_failures_increment_and_voice_attempt_window(backend):
    store, _ = _make_store(backend)
    store.set_pending_transfer(
        "alice",
        {"pending_id": "pid-ff", "amount_paise": 50000, "face_failures": 0},
        ttl_seconds=60,
    )
    assert store.increment_pending_face_failures("alice", "wrong") is None
    assert store.increment_pending_face_failures("alice", "pid-ff") == 1
    assert store.increment_pending_face_failures("alice", "pid-ff") == 2
    assert store.get_pending_transfer("alice")["face_failures"] == 2

    # Voice attempt rolling 300s window
    base_ts = time.time() - 500.0
    assert store.record_voice_attempt("alice", now_ts=base_ts, window_seconds=300) == 1
    assert store.record_voice_attempt("alice", now_ts=base_ts + 10.0, window_seconds=300) == 2
    # 350s later, those old entries have fallen outside the 300s window
    assert store.count_voice_attempts("alice", now_ts=base_ts + 350.0, window_seconds=300) == 0
    assert store.record_voice_attempt("alice", now_ts=base_ts + 350.0, window_seconds=300) == 1
    assert store.record_voice_attempt("alice", now_ts=base_ts + 350.0, window_seconds=300) == 2
    store.clear_voice_attempts("alice")
    assert store.count_voice_attempts("alice", now_ts=base_ts + 351.0, window_seconds=300) == 0


def test_create_state_store_selection_and_fail_fast(monkeypatch, caplog):
    # 1. No REDIS_URL -> InMemoryStateStore + warning
    with caplog.at_level(logging.WARNING, logger="bankvoiceai.state"):
        mem_store = create_state_store(redis_url="")
    assert isinstance(mem_store, InMemoryStateStore)
    assert "will not survive restarts" in caplog.text

    # 2. Unreachable REDIS_URL with REDIS_REQUIRED=true -> refuses startup without leaking password
    class BrokenRedisClient:
        def ping(self):
            raise ConnectionError("connection refused")

    monkeypatch.setattr(state_store.RedisStateStore, "from_url", classmethod(lambda cls, url: RedisStateStore(BrokenRedisClient())))
    with pytest.raises(RuntimeError) as exc_info:
        create_state_store(redis_url="redis://:topsecretpw123@127.0.0.1:6379/0", redis_required=True)
    assert "topsecretpw123" not in str(exc_info.value)

    # 3. Unreachable REDIS_URL with REDIS_REQUIRED=false -> falls back to InMemoryStateStore
    fallback_store = create_state_store(redis_url="redis://:topsecretpw123@127.0.0.1:6379/0", redis_required=False)
    assert isinstance(fallback_store, InMemoryStateStore)


def test_api_restart_preserves_pending_transfer_and_approves(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    original_store = get_state_store()
    server = fakeredis.FakeServer()
    store_before_restart = RedisStateStore(fakeredis.FakeRedis(server=server, decode_responses=True))
    set_state_store(store_before_restart)

    async def fake_verify(session, user, frames, **_kwargs):
        return FaceVerificationResult(
            identity_passed=True,
            liveness_passed=True,
            best_similarity=0.88,
            liveness_score=0.96,
            reason="ok",
            timings={"total_ms": 5.0},
            real_scores=[0.96],
            threshold=0.36,
            enforce=True,
            liveness_min=0.5,
            image_size=(640, 480),
            avg_brightness=120.0,
            best_box_w=130,
        )

    monkeypatch.setattr(face_verification, "verify_face_frames", fake_verify)

    try:
        login = client.post("/api/login", json={"username": "alice", "password": "password123"})
        assert login.status_code == 200
        token = login.json()["token"]

        chat_resp = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"username": "alice", "message": "send 400 to bob", "language": "en-IN"},
        )
        assert chat_resp.status_code == 200
        pending_id = chat_resp.json()["pending_id"]

        # Simulate full app restart with a brand-new RedisStateStore instance against the same server
        store_after_restart = RedisStateStore(fakeredis.FakeRedis(server=server, decode_responses=True))
        set_state_store(store_after_restart)

        approve_resp = client.post(
            "/api/transfers/approve-face",
            headers={"Authorization": f"Bearer {token}"},
            json={"pending_id": pending_id, "frames": ["dummy-b64"], "confirmed": True},
        )
        assert approve_resp.status_code == 200
        assert approve_resp.json()["success"] is True

        with Session(engine) as session:
            alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
            bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
            assert alice.savings_balance_paise == 502050
            assert bob.savings_balance_paise == 360000

        history = store_after_restart.get_chat_history("alice")
        assert len(history) >= 2
        assert not store_after_restart.has_pending_transfer("alice")
    finally:
        set_state_store(original_store)


def test_voice_login_rate_limit_in_state_store(client):
    for _ in range(5):
        r = client.post(
            "/api/voice-login",
            json={"username": "alice", "passphrase": "completely wrong voice phrase"},
        )
        assert r.status_code == 200
        assert r.json()["success"] is False
        assert r.json()["message"] == "Voice passphrase not matched."

    blocked = client.post(
        "/api/voice-login",
        json={"username": "alice", "passphrase": "my voice is my secure password"},
    )
    assert blocked.status_code == 200
    assert blocked.json()["success"] is False
    assert "Too many failed voice login attempts" in blocked.json()["message"]
