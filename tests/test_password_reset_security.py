import datetime

import pytest
from sqlmodel import Session, select

from database import engine
from models import UserTable


def _login(client, username: str = "alice", password: str = "password123"):
    return client.post("/api/login", json={"username": username, "password": password})


def _reset_password(client, username: str, answer: str, new_password: str = "NewPass123"):
    return client.post(
        "/api/forgot-password/reset",
        json={
            "username": username,
            "security_answer": answer,
            "new_password": new_password,
        },
    )


def _reset_voice(client, token: str, answer: str, mpin: str = "1111"):
    return client.post(
        "/api/settings/reset-voice",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": answer,
            "mpin": mpin,
            "new_voice_phrase": "new voice phrase",
        },
    )


def _reset_face(client, token: str, answer: str, mpin: str = "1111"):
    return client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": answer,
            "mpin": mpin,
            "face_image_base64": "ZmFrZQ==",
        },
    )


def test_get_question_no_username_leak_and_deterministic(client):
    real_resp = client.get("/api/forgot-password/get-question", params={"username": "alice"})
    assert real_resp.status_code == 200
    real_json = real_resp.json()
    assert real_json["success"] is True
    assert real_json["question"] == "What is your favorite pet's name?"

    fake1_first = client.get("/api/forgot-password/get-question", params={"username": "unknown_user_one"})
    fake1_second = client.get("/api/forgot-password/get-question", params={"username": "UNKNOWN_USER_ONE"})
    assert fake1_first.status_code == 200
    assert fake1_second.status_code == 200
    fake1_json = fake1_first.json()
    assert fake1_json == fake1_second.json()
    assert fake1_json["success"] is True
    assert isinstance(fake1_json["question"], str) and len(fake1_json["question"]) > 0
    assert set(fake1_json.keys()) == set(real_json.keys())

    # Different unknown usernames can map to different generic questions
    questions = {
        client.get("/api/forgot-password/get-question", params={"username": f"nonexistent_{i}"}).json()["question"]
        for i in range(10)
    }
    assert len(questions) >= 2

    # Real user with no configured security_question also gets 200 with identical shape (never 400/404)
    with Session(engine) as session:
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        bob.security_question = None
        session.add(bob)
        session.commit()

    bob_resp = client.get("/api/forgot-password/get-question", params={"username": "bob"})
    assert bob_resp.status_code == 200
    assert set(bob_resp.json().keys()) == set(real_json.keys())
    assert bob_resp.json()["success"] is True
    assert len(bob_resp.json()["question"]) > 0


def test_reset_unknown_user_matches_wrong_answer_response(client):
    unknown_resp = _reset_password(client, "nonexistent_user_xyz", "anything", new_password="123")
    wrong_resp = _reset_password(client, "alice", "wrong answer", new_password="123")

    assert unknown_resp.status_code == 400
    assert wrong_resp.status_code == 400
    assert unknown_resp.json() == wrong_resp.json()
    assert unknown_resp.json()["detail"] == "Incorrect username or security answer."


def test_five_wrong_answers_lock_and_expiry_restores_reset(client):
    for _ in range(4):
        resp = _reset_password(client, "alice", "wrong answer", "NewPass123")
        assert resp.status_code == 400

    # 5th wrong answer locks the account (423)
    fifth = _reset_password(client, "alice", "wrong answer", "NewPass123")
    assert fifth.status_code == 423
    assert "too many attempts" in fifth.json()["detail"].lower()

    # Correct answer while locked still returns 423 and keeps password unchanged
    locked_correct = _reset_password(client, "alice", "Spot", "NewPass123")
    assert locked_correct.status_code == 423
    assert _login(client, "alice", "NewPass123").status_code == 401
    assert _login(client, "alice", "password123").status_code == 200

    # Expire answer_locked_until in DB -> correct answer succeeds and clears lock/counter
    past_iso = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)).isoformat()
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.answer_locked_until = past_iso
        session.add(alice)
        session.commit()

    recovered = _reset_password(client, "alice", "Spot", "NewPass123")
    assert recovered.status_code == 200
    assert _login(client, "alice", "NewPass123").status_code == 200

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_answer_attempts == 0
        assert alice.answer_locked_until is None


def test_correct_answer_after_two_failures_resets_counter(client):
    for _ in range(2):
        assert _reset_password(client, "alice", "wrong answer", "NewPass123").status_code == 400

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_answer_attempts == 2

    ok_resp = _reset_password(client, "alice", "Spot", "NewPass123")
    assert ok_resp.status_code == 200

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_answer_attempts == 0
        assert alice.answer_locked_until is None

    # Requires a full 5 new failures to lock again (not 3)
    for _ in range(4):
        assert _reset_password(client, "alice", "wrong answer", "OtherPass123").status_code == 400
    assert _reset_password(client, "alice", "wrong answer", "OtherPass123").status_code == 423


def test_answer_lock_and_mpin_lock_are_independent(client):
    token = _login(client, "alice", "password123").json()["token"]

    # Lock alice's security answer
    for _ in range(4):
        assert _reset_password(client, "alice", "wrong answer", "NewPass123").status_code == 400
    assert _reset_password(client, "alice", "wrong answer", "NewPass123").status_code == 423

    # Transfer with MPIN still succeeds while security answer is locked
    transfer_resp = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "recipient_username": "bob",
            "amount": 50.0,
            "source_account": "savings",
            "mpin": "1111",
        },
    )
    assert transfer_resp.status_code == 200

    # Now lock bob's MPIN with 5 wrong MPIN transfers
    bob_token = _login(client, "bob", "password123").json()["token"]
    for _ in range(4):
        r = client.post(
            "/api/payments/transfer",
            headers={"Authorization": f"Bearer {bob_token}"},
            json={
                "username": "bob",
                "recipient_username": "alice",
                "amount": 10.0,
                "source_account": "savings",
                "mpin": "9999",
            },
        )
        assert r.status_code == 400
    lock_mpin = client.post(
        "/api/payments/transfer",
        headers={"Authorization": f"Bearer {bob_token}"},
        json={
            "username": "bob",
            "recipient_username": "alice",
            "amount": 10.0,
            "source_account": "savings",
            "mpin": "9999",
        },
    )
    assert lock_mpin.status_code == 423

    # Password reset for bob with correct security answer still succeeds despite MPIN lock
    reset_bob = _reset_password(client, "bob", "New York", "maple-river-849")
    assert reset_bob.status_code == 200
    assert _login(client, "bob", "maple-river-849").status_code == 200


def test_wrong_answers_on_reset_voice_and_face_share_counter(client):
    token = _login(client, "alice", "password123").json()["token"]

    # 2 wrong answers on reset-voice -> 400
    for _ in range(2):
        r = _reset_voice(client, token, "wrong answer")
        assert r.status_code == 400

    # 2 wrong answers on reset-face -> 400 (4 total)
    for _ in range(2):
        r = _reset_face(client, token, "wrong answer")
        assert r.status_code == 400

    # 5th failure on /api/forgot-password/reset -> 423
    fifth = _reset_password(client, "alice", "wrong answer", "NewPass123")
    assert fifth.status_code == 423

    # Subsequent reset-voice and reset-face with CORRECT answer also blocked with 423
    assert _reset_voice(client, token, "Spot").status_code == 423
    assert _reset_face(client, token, "Spot").status_code == 423


def test_new_password_min_length_enforced_after_answer_verification(client):
    # Wrong answer + short password returns answer error (cannot probe min length without knowing answer)
    probe_resp = _reset_password(client, "alice", "wrong answer", "short")
    assert probe_resp.status_code == 400
    assert probe_resp.json()["detail"] == "Incorrect username or security answer."

    # Right answer + password < 8 chars rejected with 400 and leaves password unchanged
    short_resp = _reset_password(client, "alice", "Spot", "1234567")
    assert short_resp.status_code == 400
    assert "8" in short_resp.json()["detail"]
    assert _login(client, "alice", "1234567").status_code == 401
    assert _login(client, "alice", "password123").status_code == 200

    # Valid password (>= 8 chars) resets password and allows login
    valid_resp = _reset_password(client, "alice", "Spot", "maple-river-849")
    assert valid_resp.status_code == 200
    assert _login(client, "alice", "maple-river-849").status_code == 200
    assert _login(client, "alice", "password123").status_code == 401


def test_legacy_seeded_user_with_null_question_keeps_fixed_question(client):
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.security_question = None
        session.add(alice)
        session.commit()

    resp = client.get("/api/forgot-password/get-question", params={"username": "alice"})
    assert resp.status_code == 200
    assert resp.json() == {"success": True, "question": "What is your favorite pet's name?"}
