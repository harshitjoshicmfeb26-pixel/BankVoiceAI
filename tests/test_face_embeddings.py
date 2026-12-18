import base64
import io
import logging
import math

from PIL import Image
from sqlmodel import Session, select

import inference
from database import engine
from models import UserTable
from routers import auth as auth_router
from scripts.backfill_face_embeddings import run_backfill


def _unit_vec(index: int = 0, scale: float = 1.0) -> list[float]:
    vec = [0.0] * 128
    vec[index] = scale
    return vec


def _make_colored_image_b64(color=(120, 140, 160)) -> str:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _login_alice_password(client) -> str:
    resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert resp.status_code == 200
    return resp.json()["token"]


def test_register_and_reset_face_store_128_embedding_and_clear_photo(client, monkeypatch):
    face_b64 = _make_colored_image_b64((50, 100, 150))
    expected_vec = _unit_vec(3, 1.0)

    class StubEmbedder:
        def embed(self, image_source, expand_ratio=0.01):
            return list(expected_vec)

    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: StubEmbedder())

    reg_resp = client.post(
        "/api/register",
        json={
            "username": "embeduser1",
            "password": "password123",
            "name": "Embed User",
            "voice_passphrase": "my voice phrase test",
            "mpin": "1234",
            "security_question": "Pet name?",
            "security_answer": "Rex",
            "face_image_base64": face_b64,
        },
    )
    assert reg_resp.status_code == 200
    assert reg_resp.json()["success"] is True

    # Also set face lockout state on alice first and ensure reset-face clears it
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.failed_face_attempts = 3
        alice.face_locked_until = "2099-01-01T00:00:00+00:00"
        session.add(alice)
        session.commit()

    token = _login_alice_password(client)
    reset_resp = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "face_image_base64": face_b64,
        },
    )
    assert reset_resp.status_code == 200

    with Session(engine) as session:
        u = session.exec(select(UserTable).where(UserTable.username == "embeduser1")).first()
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        for row in (u, alice):
            assert row.face_image is None
            assert row.face_model_version == inference.SFACE_MODEL_VERSION
            assert row.face_embedding is not None
            assert len(row.face_embedding) == 128
            assert math.isclose(row.face_embedding[3], 1.0, abs_tol=1e-5)
        assert alice.failed_face_attempts == 0
        assert alice.face_locked_until is None


def _challenge_and_login(client, monkeypatch, username: str, frames: list[str]):
    monkeypatch.setattr(auth_router.secrets, "choice", lambda _seq: ("left",))
    ch = client.post("/api/face-challenge", json={"username": username}).json()
    return client.post(
        "/api/face-login",
        json={"username": username, "challenge_id": ch["challenge_id"], "frames": frames},
    )


def test_face_login_calls_embed_once_and_does_not_call_compare(client, monkeypatch):
    face_b64 = _make_colored_image_b64()
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.face_embedding = _unit_vec(7, 1.0)
        alice.face_model_version = inference.SFACE_MODEL_VERSION
        alice.face_image = None
        session.add(alice)
        session.commit()

    calls = {"analyze": 0}
    mode = {"vec": _unit_vec(7, 1.0)}

    class SingleEmbedAnalyzer:
        def __init__(self):
            self.idx = 0

        def analyze_frame(self, _img):
            calls["analyze"] += 1
            yaw = 0.01 if self.idx < 3 else 0.28 * auth_router.YAW_SIGN
            self.idx = (self.idx + 1) % 10
            return {"embedding": list(mode["vec"]), "face_box_w": 150, "face_count": 1, "yaw": yaw}

        def compare(self, *args, **kwargs):
            raise AssertionError("compare() must never be called by /api/face-login")

    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: SingleEmbedAnalyzer())

    ok_resp = _challenge_and_login(client, monkeypatch, "alice", [face_b64] * 10)
    assert ok_resp.status_code == 200
    assert calls["analyze"] == 10
    assert ok_resp.json()["token"]

    mode["vec"] = _unit_vec(8, 1.0)
    bad_resp = _challenge_and_login(client, monkeypatch, "alice", [face_b64] * 10)
    assert bad_resp.status_code == 401
    assert bad_resp.json() == {"detail": "Face verification failed."}
    assert calls["analyze"] == 20


def test_missing_or_mismatched_version_returns_401_without_incrementing_failures(client, monkeypatch, caplog):
    face_b64 = _make_colored_image_b64()

    def fail_if_called():
        raise AssertionError("Analyzer should not load when user lacks current face embedding")

    monkeypatch.setattr(auth_router, "get_face_analyzer", fail_if_called)

    # 1. No embedding stored
    with caplog.at_level(logging.WARNING):
        r1 = _challenge_and_login(client, monkeypatch, "alice", [face_b64] * 10)
    assert r1.status_code == 401
    assert r1.json() == {"detail": "Face verification failed."}

    # 2. Embedding exists, but outdated model version
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.face_embedding = _unit_vec(0, 1.0)
        alice.face_model_version = "Face_Recognition@oldrevision0"
        session.add(alice)
        session.commit()

    with caplog.at_level(logging.WARNING):
        r2 = _challenge_and_login(client, monkeypatch, "alice", [face_b64] * 10)
    assert r2.status_code == 401
    assert r2.json() == {"detail": "Face verification failed."}

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 0
        assert alice.face_locked_until is None

    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert "needs re-enrolment" in log_text


def test_no_endpoint_exposes_face_fields(client, monkeypatch):
    face_b64 = _make_colored_image_b64()

    class StubEmbedder:
        def __init__(self):
            self.idx = 0

        def embed(self, image_source, expand_ratio=0.01):
            return _unit_vec(2, 1.0)

        def analyze_frame(self, _img):
            yaw = 0.01 if self.idx < 3 else 0.28 * auth_router.YAW_SIGN
            self.idx = (self.idx + 1) % 10
            return {"embedding": _unit_vec(2, 1.0), "face_box_w": 150, "face_count": 1, "yaw": yaw}

    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: StubEmbedder())

    reg = client.post(
        "/api/register",
        json={
            "username": "leakcheckuser",
            "password": "password123",
            "name": "Leak Check User",
            "voice_passphrase": "my voice phrase test",
            "mpin": "1234",
            "security_question": "Pet name?",
            "security_answer": "Rex",
            "face_image_base64": face_b64,
        },
    )
    login = client.post("/api/login", json={"username": "leakcheckuser", "password": "password123"})
    token = login.json()["token"]
    face_login = _challenge_and_login(client, monkeypatch, "leakcheckuser", [face_b64] * 10)
    state = client.get(
        "/api/state",
        params={"username": "leakcheckuser"},
        headers={"Authorization": f"Bearer {token}"},
    )
    users = client.get("/api/users", headers={"Authorization": f"Bearer {token}"})

    for resp in (reg, login, face_login, state, users):
        assert resp.status_code == 200
        body = resp.text
        assert "face_embedding" not in body
        assert "face_model_version" not in body
        assert "face_image" not in body


def test_backfill_face_embeddings_dry_run_and_apply(capsys):
    valid_b64 = _make_colored_image_b64((200, 10, 10))
    no_face_b64 = _make_colored_image_b64((10, 200, 10))

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        charlie = session.exec(select(UserTable).where(UserTable.username == "charlie")).first()
        alice.face_image = valid_b64
        bob.face_image = no_face_b64
        charlie.face_image = "not-valid-base64!!!"
        session.add_all([alice, bob, charlie])
        session.commit()

    class SelectiveBackfillAnalyzer:
        def embed(self, img):
            # Red image -> valid face; green image -> NoFaceDetectedError
            r, g, _b = img.getpixel((0, 0))
            if g > r:
                raise inference.NoFaceDetectedError("No face")
            return _unit_vec(5, 1.0)

    stub = SelectiveBackfillAnalyzer()

    # 1. Dry run leaves DB completely untouched
    dry = run_backfill(apply=False, analyzer=stub)
    assert dry["converted"] == 1
    assert dry["no_face"] == 1
    assert dry["invalid_image"] == 1
    assert dry["no_face_users"] == ["bob"]
    assert dry["invalid_image_users"] == ["charlie"]

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        charlie = session.exec(select(UserTable).where(UserTable.username == "charlie")).first()
        assert alice.face_image == valid_b64
        assert alice.face_embedding is None
        assert bob.face_image == no_face_b64
        assert charlie.face_image == "not-valid-base64!!!"

    # 2. Apply converts alice, clears bob & charlie face_image, and lists them
    applied = run_backfill(apply=True, analyzer=stub)
    assert applied["converted"] == 1
    assert applied["no_face_users"] == ["bob"]
    assert applied["invalid_image_users"] == ["charlie"]

    captured = capsys.readouterr().out
    assert "backup" in captured.lower()
    assert "bob" in captured
    assert "charlie" in captured

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        charlie = session.exec(select(UserTable).where(UserTable.username == "charlie")).first()
        assert alice.face_image is None
        assert alice.face_embedding is not None and len(alice.face_embedding) == 128
        assert alice.face_model_version == inference.SFACE_MODEL_VERSION
        assert bob.face_image is None and bob.face_embedding is None
        assert charlie.face_image is None and charlie.face_embedding is None
