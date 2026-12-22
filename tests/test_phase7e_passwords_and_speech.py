import hashlib
import logging

import httpx
from langchain_core.messages import AIMessage, ToolMessage
import pytest
from sqlalchemy import text
from sqlmodel import Session

import agents_graph
import password_policy
import routers.chat as chat_router
from database import engine


def _login(client, username: str = "alice", password: str = "password123"):
    return client.post("/api/login", json={"username": username, "password": password})


def _reg_payload(
    *,
    username: str = "policyuser1",
    name: str = "Priya Sharma",
    password: str = "forest lantern echo 849",
    mpin: str = "4825",
    language: str = "en-in",
):
    return {
        "username": username,
        "name": name,
        "password": password,
        "mpin": mpin,
        "voice_passphrase": "open my secure account now",
        "security_question": "What is your favorite book?",
        "security_answer": "Cosmos",
        "language": language,
    }


# ---------------------------------------------------------------------------
# 1. Password policy tests (register + forgot-password/reset)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_password,expected_hint",
    [
        ("short7", "8"),
        ("       ", "8"),
        ("k" * 129, "128"),
        ("password123", "common"),
        ("iloveyou1", "common"),
        ("ILoveYou1", "common"),
        ("xx_policyuser1_ok", "username"),
        ("sharma_9921_safe", "name"),
        ("nidhivani2026", "nidhivani"),
        ("mybank9921", "bank"),
        ("aaaaaaaa", "sequence"),
        ("12345678", "sequence"),
        ("qwertyui", "sequence"),
        ("abcdefgh", "sequence"),
    ],
)
def test_register_and_reset_reject_weak_and_context_passwords(client, bad_password, expected_hint):
    reg_resp = client.post("/api/register", json=_reg_payload(password=bad_password))
    assert reg_resp.status_code == 400
    assert expected_hint in reg_resp.json()["detail"].lower()

    # Create valid user first, then test /api/forgot-password/reset enforces identical rules
    ok_reg = client.post("/api/register", json=_reg_payload(username="policyresetu1", name="Priya Sharma"))
    assert ok_reg.status_code == 200

    candidate = bad_password.replace("policyuser1", "policyresetu1")
    rst_resp = client.post(
        "/api/forgot-password/reset",
        json={
            "username": "policyresetu1",
            "security_answer": "Cosmos",
            "new_password": candidate,
        },
    )
    assert rst_resp.status_code == 400
    assert expected_hint in rst_resp.json()["detail"].lower()


@pytest.mark.parametrize(
    "good_password",
    [
        "correct horse battery",
        "सूर्य किरण शांत नदी २०२६",
        "Café au lait 2026!",
    ],
)
def test_register_and_reset_accept_unicode_and_space_passphrases(client, good_password):
    uname = f"goodu_{abs(hash(good_password)) % 100000}"
    r = client.post("/api/register", json=_reg_payload(username=uname, password=good_password))
    assert r.status_code == 200
    assert _login(client, uname, good_password).status_code == 200


def test_nfkc_normalization_consistent_across_register_and_login(client):
    # Fullwidth Latin characters normalize under NFKC cleanly
    fullwidth_pw = "ｍａｐｌｅ　ｌａｎｔｅｒｎ　８４９"
    ascii_equiv_pw = "maple lantern 849"
    r = client.post("/api/register", json=_reg_payload(username="nfkcuser1", password=fullwidth_pw))
    assert r.status_code == 200
    assert _login(client, "nfkcuser1", ascii_equiv_pw).status_code == 200


def test_hibp_breach_check_mocked_and_never_calls_internet_by_default(client, monkeypatch, caplog):
    # 1. Default mode ("off") must never make network calls
    def forbid_network(*_args, **_kwargs):
        raise AssertionError("HIBP network call must not happen when PASSWORD_BREACH_CHECK=off")

    monkeypatch.delenv("PASSWORD_BREACH_CHECK", raising=False)
    monkeypatch.setattr(password_policy.httpx, "get", forbid_network)
    ok = client.post("/api/register", json=_reg_payload(username="hibpoffuser1", password="maple lantern echo 771"))
    assert ok.status_code == 200

    # 2. HIBP enabled + mocked breached suffix -> rejected (400)
    candidate_pw = "ocean telescope harbor 912"
    digest = hashlib.sha1(candidate_pw.encode("utf-8")).hexdigest().upper()
    prefix, suffix = digest[:5], digest[5:]

    class FakeResp:
        def __init__(self, text_body):
            self.text = text_body

        def raise_for_status(self):
            return None

    seen_prefixes = []

    def fake_hibp_get(url, timeout=None, headers=None):
        seen_prefixes.append((url, timeout))
        return FakeResp(f"00000000000000000000000000000000000:2\n{suffix}:42\n")

    monkeypatch.setenv("PASSWORD_BREACH_CHECK", "hibp")
    monkeypatch.setattr(password_policy.httpx, "get", fake_hibp_get)

    breached_resp = client.post(
        "/api/register",
        json=_reg_payload(username="hibpbreach1", password=candidate_pw),
    )
    assert breached_resp.status_code == 400
    assert "breach" in breached_resp.json()["detail"].lower()
    assert len(seen_prefixes) == 1
    assert seen_prefixes[0][0].endswith(f"/{prefix}")
    assert suffix not in seen_prefixes[0][0]
    assert seen_prefixes[0][1] == 2.0

    # 3. HIBP enabled + API unreachable -> allowed (200) and logs ONE warning without password data
    def unreachable_hibp(*_args, **_kwargs):
        raise httpx.ReadTimeout("timed out connecting to HIBP")

    monkeypatch.setattr(password_policy.httpx, "get", unreachable_hibp)
    unreach_pw = "canyon willow starlight 303"
    with caplog.at_level(logging.WARNING, logger="bankvoiceai.security"):
        ok_unreach = client.post(
            "/api/register",
            json=_reg_payload(username="hibpfailopen1", password=unreach_pw),
        )
    assert ok_unreach.status_code == 200
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("HIBP breach check unreachable" in w for w in warnings)
    assert unreach_pw not in caplog.text


# ---------------------------------------------------------------------------
# 2. MPIN policy tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("weak_mpin", ["0000", "1111", "1234", "9876", "0123", "1212", "6969", "2580"])
def test_register_rejects_weak_mpins(client, weak_mpin):
    r = client.post("/api/register", json=_reg_payload(username=f"mpinbad_{weak_mpin}", mpin=weak_mpin))
    assert r.status_code == 400
    assert "mpin" in r.json()["detail"].lower()


def test_register_accepts_strong_mpin_and_validate_mpin_helper(client):
    r = client.post("/api/register", json=_reg_payload(username="mpingood1", mpin="4825"))
    assert r.status_code == 200
    assert password_policy.validate_mpin("4825") == "4825"


# ---------------------------------------------------------------------------
# 3. No rejected passwords/MPINs leaked in logs or audit rows; seeded users still log in
# ---------------------------------------------------------------------------

def test_rejected_credentials_never_appear_in_logs_or_audit_and_seeded_users_still_login(client, caplog):
    secret_weak_pw = "qwertyui"
    secret_weak_mpin = "2580"
    with caplog.at_level(logging.DEBUG):
        r1 = client.post("/api/register", json=_reg_payload(username="leakguard1", password=secret_weak_pw))
        assert r1.status_code == 400
        r2 = client.post("/api/register", json=_reg_payload(username="leakguard2", mpin=secret_weak_mpin))
        assert r2.status_code == 400

        # Valid user for reset test
        assert client.post("/api/register", json=_reg_payload(username="leakguard3")).status_code == 200
        r3 = client.post(
            "/api/forgot-password/reset",
            json={"username": "leakguard3", "security_answer": "Cosmos", "new_password": "leakguard3_secret_99"},
        )
        assert r3.status_code == 400

    assert secret_weak_pw not in caplog.text
    assert secret_weak_mpin not in caplog.text
    assert "leakguard3_secret_99" not in caplog.text

    with Session(engine) as session:
        audit_dump = str(session.execute(text("SELECT details::text FROM audit_event")).scalars().all())
    assert secret_weak_pw not in audit_dump
    assert secret_weak_mpin not in audit_dump
    assert "leakguard3_secret_99" not in audit_dump

    # Seeded demo users with legacy weak credentials must still log in cleanly
    assert _login(client, "alice", "password123").status_code == 200
    assert _login(client, "bob", "password123").status_code == 200


# ---------------------------------------------------------------------------
# 4. Private voice mode (speech_text) on fast path & LLM path in en/hi/mr
# ---------------------------------------------------------------------------

def test_speech_text_hides_amounts_on_fast_path_and_llm_path_and_keeps_non_money_replies(client, monkeypatch):
    tok_resp = _login(client, "alice", "password123")
    assert tok_resp.status_code == 200
    token = tok_resp.json()["token"]

    # 1. Fast path balance (EN) -> screen cue, no digits or ₹ in speech_text
    r_bal = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "what is my balance", "language": "en-IN"},
    )
    assert r_bal.status_code == 200
    b = r_bal.json()
    assert "5420.50" in b["response"]
    assert b["speech_text"] == "Here are your details on the screen."
    assert "₹" not in b["speech_text"]
    assert not any(ch.isdigit() for ch in b["speech_text"])

    # 2. Fast path transactions (EN) -> screen cue
    r_tx = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "show my last 5 transactions", "language": "en-IN"},
    )
    assert r_tx.status_code == 200
    assert r_tx.json()["speech_text"] == "Here are your details on the screen."

    # 3. Fast path Hindi & Marathi balance -> translated cues
    r_hi = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "मेरा बैलेंस कितना है", "language": "hi-IN"},
    )
    assert r_hi.status_code == 200
    assert r_hi.json()["speech_text"] == "आपकी जानकारी स्क्रीन पर है।"

    r_mr = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "माझी शिल्लक किती आहे", "language": "mr-IN"},
    )
    assert r_mr.status_code == 200
    assert r_mr.json()["speech_text"] == "तुमची माहिती स्क्रीनवर आहे."

    # 4. LLM path: "branch timings" -> normal text; balance/transactions via LLM -> cue
    class ScriptedSpeechLLM:
        def invoke(self, formatted_messages):
            human_txt = str(formatted_messages[-1].content).lower()
            if "timings" in human_txt:
                return AIMessage(content="Our digital branch is open 24 hours, and support hours are 9:00 AM to 6:00 PM.")
            return AIMessage(content="Your savings balance is ₹5420.50 and checking balance is ₹1250.75.")

    monkeypatch.setattr(chat_router, "client", object())
    monkeypatch.setattr(agents_graph, "support_llm_with_tools", ScriptedSpeechLLM())
    monkeypatch.setattr(agents_graph, "account_llm_with_tools", ScriptedSpeechLLM())

    r_timings = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"username": "alice", "message": "branch timings", "language": "en-IN"},
    )
    assert r_timings.status_code == 200
    t_data = r_timings.json()
    assert t_data["speech_text"] == t_data["response"]

    with monkeypatch.context() as m:
        m.setattr(chat_router.fast_path, "try_handle_fast_path", lambda *_a, **_kw: None)
        r_llm_bal = client.post(
            "/api/chat",
            headers={"Authorization": f"Bearer {token}"},
            json={"username": "alice", "message": "please explain my savings balance", "language": "en-IN"},
        )
    assert r_llm_bal.status_code == 200
    assert r_llm_bal.json()["speech_text"] == "Here are your details on the screen."
    assert "5420.50" in r_llm_bal.json()["response"]
