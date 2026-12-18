import base64
import io
import logging
import math

import pytest
from PIL import Image
from sqlmodel import Session, select

import inference
import routers.auth as auth_router
import utils
from database import engine
from models import UserTable


def _unit_vec(values: dict[int, float]) -> list[float]:
    vec = [0.0] * 128
    for idx, val in values.items():
        vec[idx] = val
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _make_frame_b64(color=(125, 140, 155), size=(64, 64)) -> str:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _enroll_alice(vec=None) -> list[float]:
    stored = vec if vec is not None else _unit_vec({0: 1.0})
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.face_embedding = stored
        alice.face_model_version = inference.SFACE_MODEL_VERSION
        alice.face_image = None
        alice.failed_face_attempts = 0
        alice.face_locked_until = None
        session.add(alice)
        session.commit()
    return stored


class _StubFaceAnalyzer:
    def __init__(self, vec: list[float]):
        self.vec = list(vec)

    def extract_face(self, img):
        return {
            "embedding": list(self.vec),
            "face_box": [5.0, 5.0, 40.0, 40.0],
            "face_box_w": 40,
            "bgr": inference.SFaceAnalysis._to_bgr(img),
        }


class _ScriptedLivenessChecker:
    def __init__(self, scores: list[float]):
        self.scores = list(scores)
        self.idx = 0

    def score(self, _bgr, _face_box) -> float:
        val = self.scores[min(self.idx, len(self.scores) - 1)]
        self.idx += 1
        return float(val)


def test_face_login_request_accepts_1_to_5_frames_only(client, monkeypatch):
    stored = _enroll_alice()
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(stored))
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: _ScriptedLivenessChecker([0.9]))
    monkeypatch.setattr(utils, "PASSIVE_LIVENESS_ENFORCE", False)

    frame = _make_frame_b64()

    # Old single-field payload -> 422
    assert client.post("/api/face-login", json={"username": "alice", "face_image_base64": frame}).status_code == 422
    # Empty frames -> 422
    assert client.post("/api/face-login", json={"username": "alice", "frames": []}).status_code == 422
    # > 5 frames -> 422
    assert client.post("/api/face-login", json={"username": "alice", "frames": [frame] * 6}).status_code == 422

    # 1 frame and 5 frames -> 200
    assert client.post("/api/face-login", json={"username": "alice", "frames": [frame]}).status_code == 200
    assert client.post("/api/face-login", json={"username": "alice", "frames": [frame] * 5}).status_code == 200


def test_shadow_mode_never_blocks_low_liveness_and_logs_scores(client, monkeypatch, caplog):
    stored = _enroll_alice()
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(stored))
    monkeypatch.setattr(
        auth_router,
        "get_passive_liveness_checker",
        lambda: _ScriptedLivenessChecker([0.05, 0.12, 0.20]),
    )
    monkeypatch.setattr(utils, "PASSIVE_LIVENESS_ENFORCE", False)
    monkeypatch.setattr(utils, "PASSIVE_LIVENESS_MIN_SCORE", 0.5)

    frames = [_make_frame_b64() for _ in range(3)]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bankvoiceai.face"):
        resp = client.post("/api/face-login", json={"username": "alice", "frames": frames})

    assert resp.status_code == 200
    assert resp.json()["token"]

    logs = [rec.message for rec in caplog.records if "1:1 face login" in rec.message]
    assert len(logs) == 1
    line = logs[0]
    assert "real_scores=[0.050,0.120,0.200]" in line
    assert "liveness_score=0.120" in line
    assert "best_similarity=1.0000" in line
    assert "enforce=off" in line
    assert "elapsed_ms=" in line


def test_enforce_mode_blocks_low_score_without_counting_lockout_failure(client, monkeypatch, caplog):
    stored = _enroll_alice()
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(stored))
    monkeypatch.setattr(utils, "PASSIVE_LIVENESS_ENFORCE", True)
    monkeypatch.setattr(utils, "PASSIVE_LIVENESS_MIN_SCORE", 0.5)

    frames = [_make_frame_b64() for _ in range(3)]

    # Median of [0.10, 0.20, 0.90] is 0.20 < 0.5 -> generic 401, no lockout increment
    monkeypatch.setattr(
        auth_router,
        "get_passive_liveness_checker",
        lambda: _ScriptedLivenessChecker([0.10, 0.90, 0.20]),
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bankvoiceai.face"):
        blocked = client.post("/api/face-login", json={"username": "alice", "frames": frames})
    assert blocked.status_code == 401
    assert blocked.json() == {"detail": "Face verification failed."}
    assert any("enforce=on" in r.message and "liveness_score=0.200" in r.message for r in caplog.records)

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 0

    # Median of [0.20, 0.65, 0.80] is 0.65 >= 0.5 -> 200 OK
    monkeypatch.setattr(
        auth_router,
        "get_passive_liveness_checker",
        lambda: _ScriptedLivenessChecker([0.20, 0.65, 0.80]),
    )
    passed = client.post("/api/face-login", json={"username": "alice", "frames": frames})
    assert passed.status_code == 200


def test_identity_mismatch_still_counts_lockout_failure(client, monkeypatch):
    _enroll_alice(_unit_vec({0: 1.0}))
    wrong_person = _unit_vec({1: 1.0})
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(wrong_person))
    monkeypatch.setattr(
        auth_router,
        "get_passive_liveness_checker",
        lambda: _ScriptedLivenessChecker([0.92, 0.95, 0.91]),
    )
    monkeypatch.setattr(utils, "PASSIVE_LIVENESS_ENFORCE", True)
    monkeypatch.setattr(utils, "PASSIVE_LIVENESS_MIN_SCORE", 0.5)

    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": [_make_frame_b64() for _ in range(3)]},
    )
    assert resp.status_code == 401
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 1


def test_enrollment_and_reset_face_log_shadow_liveness_without_blocking(client, monkeypatch, caplog):
    face_b64 = _make_frame_b64()
    checker = _ScriptedLivenessChecker([0.04, 0.08])
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(_unit_vec({4: 1.0})))
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: checker)
    monkeypatch.setattr(utils, "PASSIVE_LIVENESS_ENFORCE", True)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bankvoiceai.face"):
        reg = client.post(
            "/api/register",
            json={
                "username": "passiveenroll",
                "password": "password123",
                "name": "Passive Enroll",
                "voice_passphrase": "my voice passphrase test",
                "mpin": "1234",
                "security_question": "Pet name?",
                "security_answer": "Rex",
                "face_image_base64": face_b64,
            },
        )
    assert reg.status_code == 200
    assert any("Enrollment passive liveness (shadow): real_score=0.040" in r.message for r in caplog.records)

    tok = client.post("/api/login", json={"username": "alice", "password": "password123"}).json()["token"]
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bankvoiceai.face"):
        rst = client.post(
            "/api/settings/reset-face",
            headers={"Authorization": f"Bearer {tok}"},
            json={
                "username": "alice",
                "security_answer": "Spot",
                "mpin": "1111",
                "face_image_base64": face_b64,
            },
        )
    assert rst.status_code == 200
    assert any("Enrollment passive liveness (shadow): real_score=0.080" in r.message for r in caplog.records)


def test_passive_liveness_env_loaders(monkeypatch, caplog):
    monkeypatch.delenv("PASSIVE_LIVENESS_ENFORCE", raising=False)
    monkeypatch.delenv("PASSIVE_LIVENESS_MIN_SCORE", raising=False)
    assert utils._load_passive_liveness_enforce() is False
    assert utils._load_passive_liveness_min_score() == 0.5

    monkeypatch.setenv("PASSIVE_LIVENESS_ENFORCE", "true")
    monkeypatch.setenv("PASSIVE_LIVENESS_MIN_SCORE", "0.65")
    assert utils._load_passive_liveness_enforce() is True
    assert utils._load_passive_liveness_min_score() == pytest.approx(0.65)

    with caplog.at_level(logging.WARNING, logger="bankvoiceai.security"):
        monkeypatch.setenv("PASSIVE_LIVENESS_MIN_SCORE", "1.8")
        assert utils._load_passive_liveness_min_score() == 0.5
