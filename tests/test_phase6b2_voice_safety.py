import logging

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy import text
from sqlmodel import Session

import agents_graph
from database import engine
from routers import chat as chat_router
from state_store import get_state_store
from translations import get_translated_message


def _login_user(client, username: str = "alice", password: str = "password123") -> str:
    resp = client.post("/api/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return resp.json()["token"]


def _fetch_audit_events(username: str, event_type: str):
    with Session(engine) as session:
        rows = session.execute(
            text(
                "SELECT id, event_type, channel, details FROM audit_event "
                "WHERE username = :u AND event_type = :et ORDER BY id ASC"
            ),
            {"u": username, "et": event_type},
        ).all()
    return rows


def test_simulation_amount_grounding_and_clarification_audit(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    token = _login_user(client, "bob")

    # 1a. Correction phrase + multiple numbers (Hinglish) -> no pending transfer, Hindi clarification + audit event
    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "bob", "message": "send 201 nahin tha 2007", "language": "en-in"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["pending_transfer"] is False
    assert data["language"] == "hi-in"
    assert data["response"] == get_translated_message("transfer_amount_clarification", "hi-in")
    assert not get_state_store().has_pending_transfer("bob")

    clar_rows = _fetch_audit_events("bob", "transfer_clarification_requested")
    assert len(clar_rows) >= 1
    details = clar_rows[-1][3]
    assert details["message"] == "send 201 nahin tha 2007"
    assert details["numbers"] == ["201", "2007"]

    # 1b. Pure English correction phrase -> English clarification
    resp_en = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "bob", "message": "send 200 not 100 to Alice", "language": "en-in"},
    )
    assert resp_en.status_code == 200
    assert resp_en.json()["pending_transfer"] is False
    assert resp_en.json()["response"] == get_translated_message("transfer_amount_clarification", "en-in")
    assert not get_state_store().has_pending_transfer("bob")

    # 2. "send 200 rupees to Alice" -> pending transfer for 200
    resp_200 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "bob", "message": "send 200 rupees to Alice", "language": "en-in"},
    )
    assert resp_200.status_code == 200
    assert resp_200.json()["pending_transfer"] is True
    pending = get_state_store().get_pending_transfer("bob")
    assert pending is not None
    assert pending["amount_paise"] == 20000
    assert pending["recipient_username"] == "alice"

    get_state_store().delete_pending_transfer("bob")

    # 3. "send two hundred rupees to Alice" -> pending transfer for 200
    resp_words = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "bob", "message": "send two hundred rupees to Alice", "language": "en-in"},
    )
    assert resp_words.status_code == 200
    assert resp_words.json()["pending_transfer"] is True
    pending = get_state_store().get_pending_transfer("bob")
    assert pending is not None
    assert pending["amount_paise"] == 20000
    assert pending["recipient_username"] == "alice"

    get_state_store().delete_pending_transfer("bob")

    # 4. "Rs 1,500 to Alice" -> pending transfer for 1500
    resp_comma = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "bob", "message": "send Rs 1,500 to Alice", "language": "en-in"},
    )
    assert resp_comma.status_code == 200
    assert resp_comma.json()["pending_transfer"] is True
    pending = get_state_store().get_pending_transfer("bob")
    assert pending is not None
    assert pending["amount_paise"] == 150000
    assert pending["recipient_username"] == "alice"


def test_agent_tool_call_with_ungrounded_amount_refused_and_logged(client, monkeypatch, caplog):
    token = _login_user(client, "alice")

    class MismatchTransferLLM:
        def invoke(self, formatted_messages):
            tool_msgs = [m for m in formatted_messages if isinstance(m, ToolMessage)]
            if not tool_msgs:
                # Hallucinate 2007 when user said 201 nahin tha 2007 or 200
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "send_money",
                            "args": {"recipient": "bob", "amount": 500.0, "source_account": "savings"},
                            "id": "call_mismatch_1",
                            "type": "tool_call",
                        }
                    ],
                    response_metadata={"model_name": "gemini-3.5-flash"},
                )
            return AIMessage(
                content="Should be overridden by clarification.",
                response_metadata={"model_name": "gemini-3.5-flash"},
            )

    monkeypatch.setattr(chat_router, "client", object())
    monkeypatch.setattr(chat_router.fast_path, "try_handle_fast_path", lambda *_a, **_kw: None)
    monkeypatch.setattr(agents_graph, "account_llm_with_tools", MismatchTransferLLM())

    with caplog.at_level(logging.INFO, logger="bankvoiceai.llm"):
        resp = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"username": "alice", "message": "send 200 to bob", "language": "en-in"},
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["pending_transfer"] is False
    assert data["response"] == get_translated_message("transfer_amount_clarification", "en-in")
    assert not get_state_store().has_pending_transfer("alice")

    clar_rows = _fetch_audit_events("alice", "transfer_clarification_requested")
    assert len(clar_rows) >= 1
    assert clar_rows[-1][3]["message"] == "send 200 to bob"
    assert clar_rows[-1][3]["numbers"] == ["200"]

    # Verify model + latency logging
    llm_logs = [rec.getMessage() for rec in caplog.records if rec.name == "bankvoiceai.llm"]
    assert any("model=gemini-3.5-flash" in msg and "latency_ms=" in msg for msg in llm_logs)
    assert any("Chat /api/chat completed" in msg and "total_latency_ms=" in msg for msg in llm_logs)


def test_agent_llm_201_nahin_tha_2007_refused(client, monkeypatch):
    token = _login_user(client, "alice")

    class HallucinatingCorrectionLLM:
        def invoke(self, formatted_messages):
            tool_msgs = [m for m in formatted_messages if isinstance(m, ToolMessage)]
            if not tool_msgs:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "send_money",
                            "args": {"recipient": "bob", "amount": 2007.0, "source_account": "savings"},
                            "id": "call_corr_1",
                            "type": "tool_call",
                        }
                    ],
                    response_metadata={"model_name": "gemini-3.5-flash-lite"},
                )
            return AIMessage(
                content="Sending 2007 to Bob.",
                response_metadata={"model_name": "gemini-3.5-flash-lite"},
            )

    monkeypatch.setattr(chat_router, "client", object())
    monkeypatch.setattr(agents_graph, "account_llm_with_tools", HallucinatingCorrectionLLM())

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 201 nahin tha 2007", "language": "en-in"},
    )
    assert resp.status_code == 200
    assert resp.json()["pending_transfer"] is False
    assert resp.json()["response"] == get_translated_message("transfer_amount_clarification", resp.json()["language"])
    assert not get_state_store().has_pending_transfer("alice")


def test_new_transfer_request_or_clarification_supersedes_old_pending_transfer(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    token = _login_user(client, "alice")

    # 1. Create initial pending transfer (pid_1)
    r1 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 100 to bob", "language": "en-in"},
    )
    assert r1.status_code == 200
    assert r1.json()["pending_transfer"] is True
    pid_1 = r1.json()["pending_id"]
    assert pid_1

    # 2. New transfer request while pid_1 is pending -> supersedes pid_1 with pid_2
    r2 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 200 to bob", "language": "en-in"},
    )
    assert r2.status_code == 200
    assert r2.json()["pending_transfer"] is True
    pid_2 = r2.json()["pending_id"]
    assert pid_2 and pid_2 != pid_1
    assert get_state_store().get_pending_transfer("alice")["amount_paise"] == 20000

    cancel_rows = _fetch_audit_events("alice", "transfer_cancelled")
    assert any(row[3].get("reason") == "superseded" and row[3].get("pending_id") == pid_1 for row in cancel_rows)

    # Old pid_1 must be rejected with 404 by approve-face
    old_approve_resp = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pid_1, "frames": ["dummy"]},
    )
    assert old_approve_resp.status_code == 404

    # 3. A clarification request while pid_2 is pending must also delete pid_2 and log superseded
    r3 = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 201 nahin tha 2007", "language": "en-in"},
    )
    assert r3.status_code == 200
    assert r3.json()["pending_transfer"] is False
    assert r3.json()["response"] == get_translated_message("transfer_amount_clarification", r3.json()["language"])
    assert not get_state_store().has_pending_transfer("alice")

    cancel_rows_after = _fetch_audit_events("alice", "transfer_cancelled")
    assert any(row[3].get("reason") == "superseded" and row[3].get("pending_id") == pid_2 for row in cancel_rows_after)

    old_approve_resp_2 = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pid_2, "frames": ["dummy"]},
    )
    assert old_approve_resp_2.status_code == 404


def test_approve_face_requires_confirmed_true(client, monkeypatch):
    monkeypatch.setattr(chat_router, "client", None)
    token = _login_user(client, "alice")

    resp = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "send 200 to bob", "language": "en-in"},
    )
    assert resp.status_code == 200
    pid = resp.json()["pending_id"]

    # Omitting confirmed -> 400 "Confirmation required." and pending remains intact
    no_confirm = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pid, "frames": ["dummy"]},
    )
    assert no_confirm.status_code == 400
    assert no_confirm.json()["detail"] == "Confirmation required."
    assert get_state_store().has_pending_transfer("alice")

    # Explicit confirmed: False -> 400 "Confirmation required." and pending remains intact
    false_confirm = client.post(
        "/api/transfers/approve-face",
        headers={"Authorization": f"Bearer {token}"},
        json={"pending_id": pid, "frames": ["dummy"], "confirmed": False},
    )
    assert false_confirm.status_code == 400
    assert false_confirm.json()["detail"] == "Confirmation required."
    assert get_state_store().has_pending_transfer("alice")


def test_spoken_payment_cues_never_contain_confirm_words_and_private_cues_omit_details():
    import pathlib
    import re

    app_js = pathlib.Path("static/app.js").read_text(encoding="utf-8")

    # Verify required constants exist
    assert "VOICE_PAYMENT_CONFIRM_TIMEOUT_SECONDS = 15;" in app_js
    assert "CONFIRM_ARM_DELAY_MS = 700;" in app_js

    # Parse confirm patterns directly from static/app.js
    m_phrase = re.search(r"_MODAL_CONFIRM_PHRASE_RE\s*=\s*/(.+?)/i;", app_js)
    m_word = re.search(r"_MODAL_CONFIRM_WORD_RE\s*=\s*/(.+?)/i;", app_js)
    m_indic_phrases = re.search(r"_MODAL_CONFIRM_INDIC_PHRASES\s*=\s*\[(.*?)\];", app_js, re.S)
    m_indic_words = re.search(r"_MODAL_CONFIRM_INDIC_WORDS\s*=\s*\[(.*?)\];", app_js, re.S)
    assert m_phrase and m_word and m_indic_phrases and m_indic_words

    confirm_phrase_re = re.compile(m_phrase.group(1), re.I)
    confirm_word_re = re.compile(m_word.group(1), re.I)
    indic_phrases = re.findall(r"'([^']+)'", m_indic_phrases.group(1))
    indic_words = set(re.findall(r"'([^']+)'", m_indic_words.group(1)))

    cue_keys = [
        "pm-cue-open-private",
        "pm-cue-done-private",
        "pm-cue-cancelled-private",
        "pm-cue-open-aloud",
        "pm-done-summary",
        "pm-no-confirmation",
    ]
    private_keys = {"pm-cue-open-private", "pm-cue-done-private", "pm-cue-cancelled-private"}

    langs = ["en-IN", "hi-IN", "mr-IN"]
    for idx, lang in enumerate(langs):
        next_lang = langs[idx + 1] if idx + 1 < len(langs) else None
        start = app_js.index(f"'{lang}': {{")
        end = app_js.index(f"'{next_lang}': {{") if next_lang else app_js.index("function getPaymentText")
        block = app_js[start:end]

        for key in cue_keys:
            km = re.search(rf"'{re.escape(key)}':\s*'([^']*)'", block)
            assert km is not None, f"Missing {key} for {lang}"
            template = km.group(1)

            if key in private_keys:
                assert "{amount}" not in template and "{recipient}" not in template, (
                    f"Private cue {key} ({lang}) must not include amount or recipient: {template}"
                )

            sample = template.replace("{amount}", "200").replace("{recipient}", "Alice Smith")
            lowered = sample.lower()
            assert not confirm_phrase_re.search(lowered), (
                f"Spoken cue {key} ({lang}) matched confirm phrase regex: {sample}"
            )
            assert not confirm_word_re.search(lowered), (
                f"Spoken cue {key} ({lang}) matched confirm word regex: {sample}"
            )
            for p in indic_phrases:
                assert p not in lowered, f"Spoken cue {key} ({lang}) contained '{p}': {sample}"
            tokens = [t for t in re.split(r"[\s,।!?.]+", lowered) if t]
            bad_tokens = [t for t in tokens if t in indic_words]
            assert not bad_tokens, (
                f"Spoken cue {key} ({lang}) contained Indic confirm word(s) {bad_tokens}: {sample}"
            )
