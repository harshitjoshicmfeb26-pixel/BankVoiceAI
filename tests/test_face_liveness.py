import base64
import io
import math
import threading

import numpy as np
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


def _make_frame_b64(color=(120, 140, 160), size=(64, 64)) -> str:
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


def _get_challenge(client, username="alice", forced_steps=None, monkeypatch=None) -> dict:
    if forced_steps is not None and monkeypatch is not None:
        monkeypatch.setattr(auth_router.secrets, "choice", lambda _seq: tuple(forced_steps))
    resp = client.post("/api/face-challenge", json={"username": username})
    assert resp.status_code == 200
    return resp.json()


class _ScriptedAnalyzer:
    def __init__(self, script):
        """
        script: list of either None (NoFaceDetectedError) or dict(yaw=..., embedding=..., box_w=...)
        """
        self._script = list(script)
        self._idx = 0

    def analyze_frame(self, _img):
        entry = self._script[min(self._idx, len(self._script) - 1)]
        self._idx += 1
        if entry is None:
            raise inference.NoFaceDetectedError("No face")
        return {
            "embedding": list(entry["embedding"]),
            "face_box_w": entry.get("box_w", 150),
            "face_count": entry.get("face_count", 1),
            "yaw": float(entry["yaw"]),
        }


def _yaw_for_step(step: str) -> float:
    if step == "left":
        return 0.40 * auth_router.YAW_SIGN
    if step == "right":
        return -0.40 * auth_router.YAW_SIGN
    raise ValueError(step)


def _passing_script_for_steps(steps: list[str], embedding: list[float]) -> list[dict]:
    # 3 neutral frames + 6 frames per step (9 for one step, 15 for two)
    script = [{"yaw": 0.02, "embedding": embedding} for _ in range(3)]
    for step in steps:
        y = _yaw_for_step(step)
        script.extend({"yaw": y, "embedding": embedding} for _ in range(6))
    return script


@pytest.mark.parametrize("steps", [["left"], ["right"], ["left", "right"], ["right", "left"]])
def test_liveness_passes_for_all_challenge_sequences(client, monkeypatch, steps):
    stored = _enroll_alice()
    ch = _get_challenge(client, "alice", forced_steps=steps, monkeypatch=monkeypatch)
    expected_frames = 3 + 6 * len(steps)
    assert ch["steps"] == steps
    assert ch["expires_in"] == 60
    assert ch["frames"] == expected_frames
    assert ch["interval_ms"] == 400
    assert ch["phases"] == [{"type": "neutral", "duration_ms": 1200, "frames": 3}] + [
        {"type": s, "duration_ms": 2400, "frames": 6} for s in steps
    ]

    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _ScriptedAnalyzer(_passing_script_for_steps(steps, stored)),
    )
    frames = [_make_frame_b64() for _ in range(expected_frames)]
    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": ch["challenge_id"], "frames": frames},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["token"]


def test_liveness_fails_when_all_frames_neutral(client, monkeypatch):
    stored = _enroll_alice()
    ch = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    script = [{"yaw": 0.01, "embedding": stored} for _ in range(10)]
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _ScriptedAnalyzer(script))

    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": ch["challenge_id"], "frames": [_make_frame_b64() for _ in range(10)]},
    )
    assert resp.status_code == 401
    assert resp.json() == {"detail": "Face verification failed."}
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 1


def test_liveness_fails_for_wrong_order(client, monkeypatch):
    stored = _enroll_alice()
    ch = _get_challenge(client, "alice", forced_steps=["left", "right"], monkeypatch=monkeypatch)
    # Reverse order: neutral -> right -> left (15 frames for two-step challenge)
    script = (
        [{"yaw": 0.0, "embedding": stored} for _ in range(3)]
        + [{"yaw": _yaw_for_step("right"), "embedding": stored} for _ in range(6)]
        + [{"yaw": _yaw_for_step("left"), "embedding": stored} for _ in range(6)]
    )
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _ScriptedAnalyzer(script))

    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": ch["challenge_id"], "frames": [_make_frame_b64() for _ in range(15)]},
    )
    assert resp.status_code == 401
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 1


def test_liveness_fails_when_turn_below_threshold(client, monkeypatch):
    stored = _enroll_alice()
    ch = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    # Turn reaches 0.23 (< LIVENESS_TURN_YAW=0.35), even with multiple frames -> fails
    script = (
        [{"yaw": 0.02, "embedding": stored} for _ in range(3)]
        + [{"yaw": 0.23 * auth_router.YAW_SIGN, "embedding": stored} for _ in range(6)]
    )
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _ScriptedAnalyzer(script))

    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": ch["challenge_id"], "frames": [_make_frame_b64() for _ in range(9)]},
    )
    assert resp.status_code == 401
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 1


def test_single_turned_frame_fails_and_two_consecutive_frames_pass(client, monkeypatch):
    stored = _enroll_alice()
    frames = [_make_frame_b64() for _ in range(9)]

    # 1. Single frame at 0.40 -> fails (requires 2 consecutive frames)
    ch1 = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    single_040 = (
        [{"yaw": 0.02, "embedding": stored} for _ in range(4)]
        + [{"yaw": 0.40 * auth_router.YAW_SIGN, "embedding": stored}]
        + [{"yaw": 0.02, "embedding": stored} for _ in range(4)]
    )
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _ScriptedAnalyzer(single_040))
    r1 = client.post("/api/face-login", json={"username": "alice", "challenge_id": ch1["challenge_id"], "frames": frames})
    assert r1.status_code == 401

    # 2. Two non-consecutive frames at 0.40 separated by neutral -> fails
    ch2 = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    non_consec = (
        [{"yaw": 0.02, "embedding": stored} for _ in range(3)]
        + [
            {"yaw": 0.40 * auth_router.YAW_SIGN, "embedding": stored},
            {"yaw": 0.05, "embedding": stored},
            {"yaw": 0.40 * auth_router.YAW_SIGN, "embedding": stored},
        ]
        + [{"yaw": 0.02, "embedding": stored} for _ in range(3)]
    )
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _ScriptedAnalyzer(non_consec))
    r2 = client.post("/api/face-login", json={"username": "alice", "challenge_id": ch2["challenge_id"], "frames": frames})
    assert r2.status_code == 401

    # 3. Two consecutive frames at 0.40 -> passes!
    ch3 = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    consec_040 = (
        [{"yaw": 0.02, "embedding": stored} for _ in range(3)]
        + [{"yaw": 0.40 * auth_router.YAW_SIGN, "embedding": stored} for _ in range(2)]
        + [{"yaw": 0.02, "embedding": stored} for _ in range(4)]
    )
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _ScriptedAnalyzer(consec_040))
    r3 = client.post("/api/face-login", json={"username": "alice", "challenge_id": ch3["challenge_id"], "frames": frames})
    assert r3.status_code == 200
    assert r3.json()["token"]


def test_challenge_reuse_expiry_and_wrong_username_do_not_increment_failures(client, monkeypatch):
    stored = _enroll_alice()
    frames = [_make_frame_b64() for _ in range(10)]

    # 1. Valid login consumes challenge; replaying the same challenge_id -> 401 without failure increment
    ch1 = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _ScriptedAnalyzer(_passing_script_for_steps(["left"], stored)),
    )
    first = client.post("/api/face-login", json={"username": "alice", "challenge_id": ch1["challenge_id"], "frames": frames})
    assert first.status_code == 200
    replay = client.post("/api/face-login", json={"username": "alice", "challenge_id": ch1["challenge_id"], "frames": frames})
    assert replay.status_code == 401
    assert replay.json() == {"detail": "Face verification failed."}

    # 2. Expired challenge -> 401 without failure increment
    ch2 = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    auth_router.face_challenges[ch2["challenge_id"]]["created_at"] -= 120
    expired = client.post("/api/face-login", json={"username": "alice", "challenge_id": ch2["challenge_id"], "frames": frames})
    assert expired.status_code == 401
    assert expired.json() == {"detail": "Face verification failed."}

    # 3. Wrong username (alice's challenge used for bob) -> 401 without incrementing bob or alice
    ch3 = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    wrong_user = client.post("/api/face-login", json={"username": "bob", "challenge_id": ch3["challenge_id"], "frames": frames})
    assert wrong_user.status_code == 401
    assert wrong_user.json() == {"detail": "Face verification failed."}

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        bob = session.exec(select(UserTable).where(UserTable.username == "bob")).first()
        assert alice.failed_face_attempts == 0
        assert bob.failed_face_attempts == 0


def test_unknown_username_gets_challenge_and_generic_401(client, monkeypatch):
    real_ch = _get_challenge(client, "alice")
    unk_ch = _get_challenge(client, "definitely_unknown_user_xyz")
    assert set(unk_ch.keys()) == set(real_ch.keys())
    assert unk_ch["steps"] in [["left"], ["right"], ["left", "right"], ["right", "left"]]

    login_resp = client.post(
        "/api/face-login",
        json={
            "username": "definitely_unknown_user_xyz",
            "challenge_id": unk_ch["challenge_id"],
            "frames": [_make_frame_b64() for _ in range(10)],
        },
    )
    assert login_resp.status_code == 401
    assert login_resp.json() == {"detail": "Face verification failed."}


def test_old_single_image_payload_rejected_with_422(client):
    legacy_resp = client.post(
        "/api/face-login",
        json={"username": "alice", "face_image_base64": _make_frame_b64()},
    )
    assert legacy_resp.status_code == 422

    too_few = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": "abc", "frames": [_make_frame_b64() for _ in range(5)]},
    )
    assert too_few.status_code == 422

    too_many = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": "abc", "frames": [_make_frame_b64() for _ in range(17)]},
    )
    assert too_many.status_code == 422


def test_consistency_failure_and_identity_mismatch_count_failures(client, monkeypatch):
    stored = _enroll_alice(_unit_vec({0: 1.0}))
    different_face = _unit_vec({1: 1.0})  # cosine sim = 0.0 < LIVENESS_SAME_FACE_MIN (0.30)

    # 1. Neutral matches alice, but turned frame is a different face -> consistency fails + failure counted
    ch1 = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    consistency_script = (
        [{"yaw": 0.0, "embedding": stored} for _ in range(4)]
        + [{"yaw": _yaw_for_step("left"), "embedding": different_face} for _ in range(6)]
    )
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _ScriptedAnalyzer(consistency_script))
    r1 = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": ch1["challenge_id"], "frames": [_make_frame_b64() for _ in range(10)]},
    )
    assert r1.status_code == 401

    # 2. All frames consistent (same impostor face), liveness passes, but neutral != stored -> identity fails + failure counted
    ch2 = _get_challenge(client, "alice", forced_steps=["right"], monkeypatch=monkeypatch)
    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _ScriptedAnalyzer(_passing_script_for_steps(["right"], different_face)),
    )
    r2 = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": ch2["challenge_id"], "frames": [_make_frame_b64() for _ in range(10)]},
    )
    assert r2.status_code == 401

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 2


def test_more_than_half_dark_frames_returns_400_without_counting(client, monkeypatch):
    stored = _enroll_alice()
    ch = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    dark = _make_frame_b64(color=(10, 10, 10))
    bright = _make_frame_b64(color=(130, 140, 150))

    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: (_ for _ in ()).throw(AssertionError("Model must not run on dark submission")),
    )

    frames = [dark] * 6 + [bright] * 4  # 6/10 dark > half
    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": ch["challenge_id"], "frames": frames},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == "Image too dark. Please add light and try again."

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 0


def test_fewer_than_six_face_frames_fails_and_counts(client, monkeypatch):
    stored = _enroll_alice()
    ch = _get_challenge(client, "alice", forced_steps=["left"], monkeypatch=monkeypatch)
    script = (
        [{"yaw": 0.0, "embedding": stored} for _ in range(2)]
        + [{"yaw": _yaw_for_step("left"), "embedding": stored} for _ in range(3)]
        + [None] * 5  # Only 5 faces detected < 6
    )
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _ScriptedAnalyzer(script))

    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "challenge_id": ch["challenge_id"], "frames": [_make_frame_b64() for _ in range(10)]},
    )
    assert resp.status_code == 401
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 1


def test_sface_analyze_frame_computes_yaw_and_matches_embed():
    class _StubDetector:
        def __init__(self, faces):
            self._faces = faces

        def setInputSize(self, _sz):
            pass

        def detect(self, _bgr):
            return 1, self._faces

    class _StubRecognizer:
        def alignCrop(self, _bgr, _face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, _aligned):
            v = np.zeros((1, 128), dtype=np.float32)
            v[0, 3] = 2.0
            return v

    sface = inference.SFaceAnalysis.__new__(inference.SFaceAnalysis)
    sface._lock = threading.Lock()
    sface.recognizer = _StubRecognizer()
    # Two faces; largest has width=120, eye1_x=100, eye2_x=160, nose_x=148 => midpoint=130, eye_dist=60, yaw=(148-130)/60=+0.30
    faces = np.array(
        [
            [0.0, 0.0, 30.0, 30.0] + [10.0, 10.0, 20.0, 10.0, 15.0, 15.0] + [0.0] * 4 + [0.9],
            [40.0, 40.0, 120.0, 140.0, 100.0, 80.0, 160.0, 80.0, 148.0, 100.0, 105.0, 125.0, 155.0, 125.0, 0.95],
        ],
        dtype=np.float32,
    )
    sface.detector = _StubDetector(faces)

    img = Image.new("RGB", (640, 480), color=(120, 130, 140))
    res = sface.analyze_frame(img)
    assert res["face_count"] == 2
    assert res["face_box_w"] == 120
    assert math.isclose(res["yaw"], 0.30, abs_tol=1e-5)
    assert res["embedding"] == sface.embed(img)
