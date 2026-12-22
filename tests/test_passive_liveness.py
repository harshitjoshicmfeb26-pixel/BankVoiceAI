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


def _make_frame_b64(color=(125, 140, 155), size=(128, 128)) -> str:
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
    def __init__(self, vec: list[float], box_w: float = 120.0):
        self.vec = list(vec)
        self.box_w = float(box_w)

    def extract_face(self, img):
        return {
            "embedding": list(self.vec),
            "face_box": [5.0, 5.0, self.box_w, self.box_w],
            "face_box_w": int(round(self.box_w)),
            "bgr": inference.SFaceAnalysis._to_bgr(img),
        }


class _ScriptedLivenessChecker:
    def __init__(self, scores: list[float]):
        self.scores = list(scores)
        self.idx = 0
        self.calls = 0

    def score(self, _bgr, _face_box) -> float:
        self.calls += 1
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
    assert utils.PASSIVE_LIVENESS_ENFORCE is True
    assert utils.PASSIVE_LIVENESS_MIN_SCORE == 0.5

    stored = _enroll_alice()
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(stored))

    frames = [_make_frame_b64() for _ in range(3)]

    # Median of [0.10, 0.20, 0.90] is 0.20 < 0.5 -> 401 guidance detail, no lockout increment
    monkeypatch.setattr(
        auth_router,
        "get_passive_liveness_checker",
        lambda: _ScriptedLivenessChecker([0.10, 0.90, 0.20]),
    )
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bankvoiceai.face"):
        blocked = client.post("/api/face-login", json={"username": "alice", "frames": frames})
    assert blocked.status_code == 401
    assert blocked.json() == {"detail": "Face not verified. Please look directly at the camera."}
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
    assert passed.json()["token"]


def test_face_login_narrow_face_box_returns_400_without_liveness_or_lockout(client, monkeypatch):
    stored = _enroll_alice()
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(stored, box_w=79.0))
    checker = _ScriptedLivenessChecker([0.95])
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: checker)

    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": [_make_frame_b64() for _ in range(3)]},
    )
    assert resp.status_code == 400
    assert resp.json() == {"detail": "Please move closer to the camera."}
    assert checker.calls == 0

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 0
        assert alice.face_locked_until is None


def test_identity_mismatch_still_counts_lockout_failure(client, monkeypatch):
    _enroll_alice(_unit_vec({0: 1.0}))
    wrong_person = _unit_vec({1: 1.0})
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(wrong_person))
    monkeypatch.setattr(
        auth_router,
        "get_passive_liveness_checker",
        lambda: _ScriptedLivenessChecker([0.92, 0.95, 0.91]),
    )

    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": [_make_frame_b64() for _ in range(3)]},
    )
    assert resp.status_code == 401
    assert resp.json() == {"detail": "Face verification failed."}
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 1


def test_enrollment_and_reset_face_enforce_liveness_and_face_width(client, monkeypatch):
    face_b64 = _make_frame_b64()
    tok = client.post("/api/login", json={"username": "alice", "password": "password123"}).json()["token"]

    # 1. Tiny face (< 80 px) at register & reset-face -> 400 without running liveness, stores nothing
    tiny_checker = _ScriptedLivenessChecker([0.95])
    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _StubFaceAnalyzer(_unit_vec({4: 1.0}), box_w=79.0),
    )
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: tiny_checker)

    reg_tiny = client.post(
        "/api/register",
        json={
            "username": "tinyenroll1",
            "password": "maple-river-849",
            "name": "Tiny Enroll",
            "voice_passphrase": "my voice passphrase test",
            "mpin": "4825",
            "security_question": "Pet name?",
            "security_answer": "Rex",
            "face_image_base64": face_b64,
        },
    )
    assert reg_tiny.status_code == 400
    assert reg_tiny.json() == {"detail": "Please move closer to the camera."}

    rst_tiny = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {tok}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "face_image_base64": face_b64,
        },
    )
    assert rst_tiny.status_code == 400
    assert rst_tiny.json() == {"detail": "Please move closer to the camera."}
    assert tiny_checker.calls == 0

    # 2. Low liveness (< 0.5) at register & reset-face -> 400 and stores nothing
    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _StubFaceAnalyzer(_unit_vec({4: 1.0}), box_w=120.0),
    )
    monkeypatch.setattr(
        auth_router,
        "get_passive_liveness_checker",
        lambda: _ScriptedLivenessChecker([0.12, 0.25]),
    )

    reg_spoof = client.post(
        "/api/register",
        json={
            "username": "spoofenroll1",
            "password": "maple-river-849",
            "name": "Spoof Enroll",
            "voice_passphrase": "my voice passphrase test",
            "mpin": "4825",
            "security_question": "Pet name?",
            "security_answer": "Rex",
            "face_image_base64": face_b64,
        },
    )
    assert reg_spoof.status_code == 400
    assert reg_spoof.json() == {
        "detail": "Face scan could not be verified as live. Please retake it in good light."
    }

    rst_spoof = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {tok}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "face_image_base64": face_b64,
        },
    )
    assert rst_spoof.status_code == 400
    assert rst_spoof.json() == {
        "detail": "Face scan could not be verified as live. Please retake it in good light."
    }

    with Session(engine) as session:
        assert session.exec(select(UserTable).where(UserTable.username == "tinyenroll1")).first() is None
        assert session.exec(select(UserTable).where(UserTable.username == "spoofenroll1")).first() is None
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.face_embedding is None
        assert alice.face_model_version is None

    # 3. Valid face size (>= 80) and live score (>= 0.5) -> succeeds
    monkeypatch.setattr(
        auth_router,
        "get_passive_liveness_checker",
        lambda: _ScriptedLivenessChecker([0.85, 0.90]),
    )
    reg_ok = client.post(
        "/api/register",
        json={
            "username": "liveenroll1",
            "password": "maple-river-849",
            "name": "Live Enroll",
            "voice_passphrase": "my voice passphrase test",
            "mpin": "4825",
            "security_question": "Pet name?",
            "security_answer": "Rex",
            "face_image_base64": face_b64,
        },
    )
    assert reg_ok.status_code == 200

    rst_ok = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {tok}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "face_image_base64": face_b64,
        },
    )
    assert rst_ok.status_code == 200

    with Session(engine) as session:
        u = session.exec(select(UserTable).where(UserTable.username == "liveenroll1")).first()
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert u is not None and u.face_embedding is not None
        assert alice.face_embedding is not None


def test_passive_liveness_env_loaders(monkeypatch, caplog):
    monkeypatch.delenv("PASSIVE_LIVENESS_ENFORCE", raising=False)
    monkeypatch.delenv("PASSIVE_LIVENESS_MIN_SCORE", raising=False)
    assert utils._load_passive_liveness_enforce() is True
    assert utils._load_passive_liveness_min_score() == 0.5

    monkeypatch.setenv("PASSIVE_LIVENESS_ENFORCE", "false")
    monkeypatch.setenv("PASSIVE_LIVENESS_MIN_SCORE", "0.65")
    assert utils._load_passive_liveness_enforce() is False
    assert utils._load_passive_liveness_min_score() == pytest.approx(0.65)

    monkeypatch.setenv("PASSIVE_LIVENESS_ENFORCE", "true")
    assert utils._load_passive_liveness_enforce() is True

    with caplog.at_level(logging.WARNING, logger="bankvoiceai.security"):
        monkeypatch.setenv("PASSIVE_LIVENESS_MIN_SCORE", "1.8")
        assert utils._load_passive_liveness_min_score() == 0.5
