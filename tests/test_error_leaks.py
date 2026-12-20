import logging

from assistant import current_user_var, send_money
from routers import accounts as accounts_router
from routers import chat as chat_router
from routers import document as document_router
from state_store import get_state_store
from transfers import TransferError


def _login_alice(client) -> str:
    resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert resp.status_code == 200
    return resp.json()["token"]


def _start_pending_alice_to_bob(amount: float = 100.0) -> None:
    store = get_state_store()
    store.delete_pending_transfer("alice")
    current_user_var.set("alice")
    msg = send_money(recipient="bob", amount=amount, source_account="savings")
    assert store.has_pending_transfer("alice"), f"Expected pending transfer, got: {msg}"


def test_accounts_transactions_hides_internal_error_and_logs(client, monkeypatch, caplog):
    token = _login_alice(client)

    def broken_select(*_args, **_kwargs):
        raise Exception("SECRET_DB_DETAIL")

    monkeypatch.setattr(accounts_router, "select", broken_select)

    with caplog.at_level(logging.ERROR):
        resp = client.get(
            "/api/transactions",
            params={"username": "alice"},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == 500
    assert resp.json() == {"detail": "Something went wrong. Please try again."}
    assert "SECRET_DB_DETAIL" not in resp.text
    assert any(rec.levelno >= logging.ERROR and rec.exc_info for rec in caplog.records)


def test_accounts_state_hides_internal_error_and_logs(client, monkeypatch, caplog):
    token = _login_alice(client)

    def broken_state(*_args, **_kwargs):
        raise Exception("SECRET_DB_DETAIL")

    monkeypatch.setattr(accounts_router, "get_user_current_state", broken_state)

    with caplog.at_level(logging.ERROR):
        resp = client.get(
            "/api/state",
            params={"username": "alice"},
            headers={"Authorization": f"Bearer {token}"},
        )

    assert resp.status_code == 500
    assert resp.json() == {"detail": "Something went wrong. Please try again."}
    assert "SECRET_DB_DETAIL" not in resp.text
    assert any(rec.levelno >= logging.ERROR and rec.exc_info for rec in caplog.records)


def test_document_download_pdf_hides_internal_error_and_logs(client, monkeypatch, caplog):
    def broken_b64decode(*_args, **_kwargs):
        raise Exception("SECRET_DB_DETAIL")

    monkeypatch.setattr(document_router.base64, "b64decode", broken_b64decode)

    with caplog.at_level(logging.ERROR):
        resp = client.post(
            "/api/download-pdf",
            data={"data": "AAAA", "filename": "statement.pdf"},
        )

    assert resp.status_code == 400
    assert resp.json() == {"detail": "Invalid PDF data."}
    assert "SECRET_DB_DETAIL" not in resp.text
    assert any(rec.levelno >= logging.ERROR and rec.exc_info for rec in caplog.records)


def test_chat_voice_transfer_hides_unexpected_error_but_keeps_transfer_error(client, monkeypatch, caplog):
    token = _login_alice(client)

    # 1. Generic unexpected Exception -> masked in chat reply and logged
    _start_pending_alice_to_bob(100.0)

    def broken_execute_transfer(**_kwargs):
        raise Exception("SECRET_DB_DETAIL")

    monkeypatch.setattr(chat_router, "execute_transfer", broken_execute_transfer)

    with caplog.at_level(logging.ERROR):
        resp_err = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"username": "alice", "message": "1111", "language": "en-in"},
        )

    assert resp_err.status_code == 200
    assert "SECRET_DB_DETAIL" not in resp_err.text
    assert "SECRET_DB_DETAIL" not in resp_err.json()["response"]
    assert "an internal error occurred" in resp_err.json()["response"]
    assert any(rec.levelno >= logging.ERROR and rec.exc_info for rec in caplog.records)

    # 2. User-facing TransferError -> message still reaches chat reply unchanged
    _start_pending_alice_to_bob(100.0)

    def domain_transfer_error(**_kwargs):
        raise TransferError("Insufficient balance for requested transfer.")

    monkeypatch.setattr(chat_router, "execute_transfer", domain_transfer_error)

    resp_domain = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "1111", "language": "en-in"},
    )

    assert resp_domain.status_code == 200
    assert "Insufficient balance for requested transfer." in resp_domain.json()["response"]
