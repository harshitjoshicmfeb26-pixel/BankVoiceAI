import logging

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError
from sqlmodel import Session, select

from agents_graph import tool_execution_node
from assistant import current_user_var, send_money
from database import engine
from models import UserTable
from routers import chat as chat_router
from state_store import get_state_store
from utils import normalize_spoken_digits


def _login_alice(client) -> str:
    resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert resp.status_code == 200
    return resp.json()["token"]


def _start_pending_alice_to_bob(amount: float = 100.0) -> None:
    get_state_store().delete_pending_transfer("alice")
    current_user_var.set("alice")
    msg = send_money(recipient="bob", amount=amount, source_account="savings")
    assert get_state_store().has_pending_transfer("alice"), f"Expected pending transfer, got: {msg}"


@pytest.mark.parametrize("non_cancel_msg", ["Nora", "I know", "now"])
def test_pending_transfer_does_not_cancel_on_substring_words(client, non_cancel_msg):
    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": non_cancel_msg, "language": "en-in"},
    )
    assert resp.status_code == 200
    assert resp.json()["pending_transfer"] is True
    assert get_state_store().has_pending_transfer("alice")


@pytest.mark.parametrize("cancel_msg", ["no", "cancel", "नको", "रद्द"])
def test_pending_transfer_cancels_on_whole_cancel_words(client, cancel_msg):
    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": cancel_msg, "language": "en-in"},
    )
    assert resp.status_code == 200
    assert resp.json()["pending_transfer"] is False
    assert not get_state_store().has_pending_transfer("alice")


def test_mpin_precedes_cancel_when_both_present(client):
    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111 no", "language": "en-in"},
    )
    assert resp.status_code == 200
    assert resp.json()["pending_transfer"] is False
    assert "Bob Jones" in resp.json()["response"]
    assert "100.00" in resp.json()["response"]

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance_paise == 532050
        assert bob.savings_balance_paise == 330000

    history_contents = [str(m.content) for m in get_state_store().get_chat_history("alice")]
    assert "[MPIN entered]" in history_contents
    assert all("1111" not in txt for txt in history_contents)


@pytest.mark.parametrize("spoken_mpin", ["एक एक एक एक", "११११", "one one one one"])
def test_spoken_digits_hindi_devanagari_and_english_confirm_transfer(client, spoken_mpin):
    assert normalize_spoken_digits("दोन पाच सहा नऊ") == "2569"
    assert normalize_spoken_digits("शून्य चार सात आठ") == "0478"

    token = _login_alice(client)
    _start_pending_alice_to_bob(100.0)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": spoken_mpin, "language": "en-in"},
    )
    assert resp.status_code == 200
    assert resp.json()["pending_transfer"] is False
    assert "Bob Jones" in resp.json()["response"]
    assert "100.00" in resp.json()["response"]

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance_paise == 532050
        assert bob.savings_balance_paise == 330000

    history_contents = [str(m.content) for m in get_state_store().get_chat_history("alice")]
    assert "[MPIN entered]" in history_contents


def test_simulation_mode_send_money_creates_pending_transfer_without_crash(client, monkeypatch):
    monkeypatch.setattr(chat_router.fast_path, "try_handle_fast_path", lambda *_a, **_kw: None)
    token = _login_alice(client)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 100 to bob", "language": "en-in"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pending_transfer"] is True
    assert data["active_agent"] == "Simulation (Account Specialist)"
    pending = get_state_store().get_pending_transfer("alice")
    assert pending is not None
    assert pending["recipient_username"] == "bob"
    assert pending["amount_paise"] == 10000


def test_graph_recursion_error_returns_polite_reply_with_clean_history(client, monkeypatch):
    token = _login_alice(client)
    captured_config = {}

    def fake_invoke(inputs, config=None):
        captured_config["config"] = config
        raise GraphRecursionError("Recursion limit reached")

    monkeypatch.setattr(chat_router, "client", object())
    monkeypatch.setattr(chat_router.fast_path, "try_handle_fast_path", lambda *_a, **_kw: None)
    monkeypatch.setattr(chat_router.agents_graph, "invoke", fake_invoke)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 100 to bob", "language": "en-in"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert captured_config["config"] == {"recursion_limit": 12}
    assert "please rephrase" in data["response"].lower()
    assert data["pending_transfer"] is False
    assert not get_state_store().has_pending_transfer("alice")

    history_contents = [str(m.content) for m in get_state_store().get_chat_history("alice")]
    assert history_contents == ["send 100 to bob", data["response"]]

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.savings_balance_paise == 542050
        assert bob.savings_balance_paise == 320000


def test_unexpected_value_error_does_not_fallback_to_simulation_and_logs(client, monkeypatch, caplog):
    token = _login_alice(client)

    def fake_invoke(inputs, config=None):
        raise ValueError("internal secret bug")

    monkeypatch.setattr(chat_router, "client", object())
    monkeypatch.setattr(chat_router.fast_path, "try_handle_fast_path", lambda *_a, **_kw: None)
    monkeypatch.setattr(chat_router.agents_graph, "invoke", fake_invoke)

    with caplog.at_level(logging.ERROR):
        resp = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"username": "alice", "message": "send 100 to bob", "language": "en-in"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["pending_transfer"] is False
    assert not get_state_store().has_pending_transfer("alice")
    assert "[simulation mode]" not in data["response"].lower()
    assert "internal secret bug" not in data["response"]
    assert any(rec.levelno >= logging.ERROR and rec.exc_info for rec in caplog.records)


def test_api_timeout_falls_back_to_simulation_mode(client, monkeypatch):
    token = _login_alice(client)

    def fake_invoke(inputs, config=None):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(chat_router, "client", object())
    monkeypatch.setattr(chat_router.fast_path, "try_handle_fast_path", lambda *_a, **_kw: None)
    monkeypatch.setattr(chat_router.agents_graph, "invoke", fake_invoke)

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 100 to bob", "language": "en-in"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pending_transfer"] is True
    assert data["active_agent"] == "Simulation (Account Specialist)"


def test_tool_execution_node_hides_raw_exception_and_logs(monkeypatch, caplog):
    def broken_tool(**kwargs):
        raise RuntimeError("sensitive database stack details")

    monkeypatch.setattr("agents_graph.get_balance", broken_tool)
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "get_balance", "args": {}, "id": "call_1", "type": "tool_call"}],
    )

    with caplog.at_level(logging.ERROR):
        out = tool_execution_node({"messages": [ai_msg]})

    assert len(out["messages"]) == 1
    assert out["messages"][0].content == "Tool failed"
    assert "sensitive database stack details" not in out["messages"][0].content
    assert any(rec.levelno >= logging.ERROR and rec.exc_info for rec in caplog.records)
