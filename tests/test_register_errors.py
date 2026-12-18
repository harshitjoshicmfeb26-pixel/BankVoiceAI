import base64
import io
import logging

from PIL import Image
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session


def _register_payload(username: str = "raceuser1"):
    return {
        "username": username,
        "password": "password123",
        "name": "Race User",
        "voice_passphrase": "my voice phrase test",
        "mpin": "1234",
        "security_question": "Pet name?",
        "security_answer": "Rex",
    }


def _make_dummy_image_b64() -> str:
    img = Image.new("RGB", (64, 64), color=(100, 120, 140))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_register_integrity_error_returns_400_username_exists(client, monkeypatch):
    def fake_commit(self):
        raise IntegrityError(
            "INSERT INTO user ...",
            {},
            Exception("duplicate key value violates unique constraint (psycopg2.errors.UniqueViolation) SQL"),
        )

    monkeypatch.setattr(Session, "commit", fake_commit)

    resp = client.post("/api/register", json=_register_payload("race_dup_user"))
    assert resp.status_code == 400
    assert resp.json() == {"detail": "Username already exists."}


def test_register_unexpected_exception_returns_generic_500_without_sql_details(client, monkeypatch, caplog):
    def fake_commit(self):
        raise RuntimeError("INSERT INTO user failed in psycopg2 SQL driver")

    monkeypatch.setattr(Session, "commit", fake_commit)

    with caplog.at_level(logging.ERROR):
        resp = client.post("/api/register", json=_register_payload("race_err_user"))

    assert resp.status_code == 500
    assert resp.json() == {"detail": "Registration failed. Please try again."}
    assert "INSERT" not in resp.text
    assert "psycopg2" not in resp.text
    assert "SQL" not in resp.text
    assert any(rec.levelno >= logging.ERROR and rec.exc_info for rec in caplog.records)


def test_face_login_logs_unknown_username_and_no_face_enrolled(client, caplog):
    face_b64 = _make_dummy_image_b64()
    frames = [face_b64] * 10
    unk_ch = client.post("/api/face-challenge", json={"username": "missing_user"}).json()
    alice_ch = client.post("/api/face-challenge", json={"username": "alice"}).json()

    with caplog.at_level(logging.WARNING):
        unk = client.post(
            "/api/face-login",
            json={"username": "missing_user", "challenge_id": unk_ch["challenge_id"], "frames": frames},
        )
        no_face = client.post(
            "/api/face-login",
            json={"username": "alice", "challenge_id": alice_ch["challenge_id"], "frames": frames},
        )

    assert unk.status_code == 401
    assert no_face.status_code == 401
    assert unk.json() == {"detail": "Face verification failed."}
    assert no_face.json() == {"detail": "Face verification failed."}

    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "unknown username 'missing_user'" in messages
    assert "no current face embedding for 'alice'" in messages
