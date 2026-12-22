import base64
import datetime
import io

import numpy as np
import pytest
from PIL import Image
from sqlmodel import Session, select

import inference
from database import engine
from models import UserTable
from routers import auth as auth_router


def _unit_vec(index: int = 0, value: float = 1.0) -> list[float]:
    vec = [0.0] * 128
    vec[index] = value
    return vec


def _make_dummy_image_b64() -> str:
    img = Image.new("RGB", (128, 128), color=(120, 140, 160))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _enroll_alice_face(vec: list[float] | None = None) -> None:
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.face_embedding = vec if vec is not None else _unit_vec(0, 1.0)
        alice.face_model_version = inference.SFACE_MODEL_VERSION
        alice.face_image = None
        session.add(alice)
        session.commit()


def _login_alice_password(client) -> str:
    resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert resp.status_code == 200
    return resp.json()["token"]


class _StubLivenessChecker:
    def score(self, _bgr, _box):
        return 0.9


class _StubFaceAnalyzer:
    def __init__(self, embed_vec=None, detect_ok=True, raise_on_embed=None):
        self.embed_vec = embed_vec if embed_vec is not None else _unit_vec(0, 1.0)
        self.detect_ok = detect_ok
        self.raise_on_embed = raise_on_embed

    def embed(self, image_source, expand_ratio=0.01):
        if self.raise_on_embed is not None:
            raise self.raise_on_embed
        if not self.detect_ok:
            no_face_cls = getattr(inference, "NoFaceDetectedError", None)
            if no_face_cls is not None:
                raise no_face_cls("No face detected in image.")
            raise RuntimeError("No face detected in image.")
        return list(self.embed_vec)


def test_face_login_requires_username_and_disables_1_to_n(client, monkeypatch):
    face_b64 = _make_dummy_image_b64()
    _enroll_alice_face()

    analyzer_calls = {"count": 0}

    def counting_get_analyzer():
        analyzer_calls["count"] += 1
        return _StubFaceAnalyzer(embed_vec=_unit_vec(0, 1.0))

    monkeypatch.setattr(auth_router, "get_face_analyzer", counting_get_analyzer)
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: _StubLivenessChecker())

    resp = client.post("/api/face-login", json={"frames": [face_b64]})
    assert resp.status_code == 422
    assert analyzer_calls["count"] == 0


def test_face_login_generic_401_for_all_failure_modes(client, monkeypatch):
    face_b64 = _make_dummy_image_b64()
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: _StubLivenessChecker())

    # 1. Unknown user
    resp_unknown = client.post(
        "/api/face-login",
        json={"username": "no_such_user", "frames": [face_b64]},
    )

    # 2. User with no face enrolled (alice starts with face_embedding=None)
    resp_no_enrolled = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": [face_b64]},
    )

    # Enroll alice with embedding [1, 0, ...]
    _enroll_alice_face(_unit_vec(0, 1.0))

    # 3. No face detected in live image
    no_face_cls = getattr(inference, "NoFaceDetectedError", None)
    assert no_face_cls is not None, "NoFaceDetectedError must exist in inference.py"
    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _StubFaceAnalyzer(raise_on_embed=no_face_cls("No face")),
    )
    resp_no_face = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": [face_b64]},
    )

    # 4. Below-threshold mismatch (orthogonal vector [0, 1, 0, ...] -> cosine similarity 0.0)
    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _StubFaceAnalyzer(embed_vec=_unit_vec(1, 1.0)),
    )
    resp_mismatch = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": [face_b64]},
    )

    for resp in (resp_unknown, resp_no_enrolled, resp_no_face, resp_mismatch):
        assert resp.status_code == 401
        assert resp.json() == {"detail": "Face verification failed."}
        raw_lower = resp.text.lower()
        assert "similarity" not in raw_lower
        assert "threshold" not in raw_lower

    # Invalid image returns fixed 400 detail
    bad_img = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": ["!!!not-valid-base64!!!"]},
    )
    assert bad_img.status_code == 400
    assert bad_img.json() == {"detail": "Invalid image."}


def test_face_login_lockout_and_unknown_user_never_locked(client, monkeypatch):
    face_b64 = _make_dummy_image_b64()
    _enroll_alice_face(_unit_vec(0, 1.0))
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: _StubLivenessChecker())

    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _StubFaceAnalyzer(embed_vec=_unit_vec(1, 1.0)),
    )

    for _ in range(4):
        r = client.post("/api/face-login", json={"username": "alice", "frames": [face_b64]})
        assert r.status_code == 401

    # 5th failure triggers 423 lockout
    fifth = client.post("/api/face-login", json={"username": "alice", "frames": [face_b64]})
    assert fifth.status_code == 423
    assert "locked" in fifth.json()["detail"].lower()

    # Even with a valid matching face (and without calling get_face_analyzer), locked user gets 423
    called = {"count": 0}

    def fail_if_called():
        called["count"] += 1
        return _StubFaceAnalyzer(embed_vec=_unit_vec(0, 1.0))

    monkeypatch.setattr(auth_router, "get_face_analyzer", fail_if_called)
    locked_correct = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": [face_b64]},
    )
    assert locked_correct.status_code == 423
    assert called["count"] == 0

    # Unknown username must never get 423 even after 6+ attempts
    for _ in range(6):
        unk = client.post("/api/face-login", json={"username": "ghost_user", "frames": [face_b64]})
        assert unk.status_code == 401

    # Expiring lock restores access
    past_iso = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)).isoformat()
    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert hasattr(alice, "face_locked_until")
        alice.face_locked_until = past_iso
        session.add(alice)
        session.commit()

    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _StubFaceAnalyzer(embed_vec=_unit_vec(0, 1.0)),
    )
    recovered = client.post("/api/face-login", json={"username": "alice", "frames": [face_b64]})
    assert recovered.status_code == 200
    assert recovered.json()["token"]


def test_face_login_success_returns_token_and_resets_failures(client, monkeypatch):
    face_b64 = _make_dummy_image_b64()
    _enroll_alice_face(_unit_vec(0, 1.0))
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: _StubLivenessChecker())

    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _StubFaceAnalyzer(embed_vec=_unit_vec(1, 1.0)),
    )
    for _ in range(2):
        assert client.post(
            "/api/face-login", json={"username": "alice", "frames": [face_b64]}
        ).status_code == 401

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert hasattr(alice, "failed_face_attempts")
        assert alice.failed_face_attempts == 2

    monkeypatch.setattr(
        auth_router,
        "get_face_analyzer",
        lambda: _StubFaceAnalyzer(embed_vec=_unit_vec(0, 1.0)),
    )
    ok = client.post("/api/face-login", json={"username": "alice", "frames": [face_b64]})
    assert ok.status_code == 200
    data = ok.json()
    assert data["success"] is True
    assert data["username"] == "alice"
    assert isinstance(data["token"], str) and len(data["token"]) > 0

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 0
        assert alice.face_locked_until is None


def test_face_login_model_load_failure_returns_503_without_details(client, monkeypatch):
    face_b64 = _make_dummy_image_b64()
    _enroll_alice_face()

    def broken_loader():
        raise RuntimeError("secret-hf-hub-internal-path-error")

    monkeypatch.setattr(auth_router, "get_face_analyzer", broken_loader)

    resp = client.post(
        "/api/face-login",
        json={"username": "alice", "frames": [face_b64]},
    )
    assert resp.status_code == 503
    assert resp.json() == {"detail": "Face login is temporarily unavailable."}
    assert "secret-hf-hub-internal-path-error" not in resp.text


def test_register_and_reset_face_validate_detected_face(client, monkeypatch):
    face_b64 = _make_dummy_image_b64()
    token = _login_alice_password(client)

    # 1. Stub reporting NO face -> both /api/register and /api/settings/reset-face return 400 and store nothing
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(detect_ok=False))
    monkeypatch.setattr(auth_router, "get_passive_liveness_checker", lambda: _StubLivenessChecker())

    reg_fail = client.post(
        "/api/register",
        json={
            "username": "nofaceuser1",
            "password": "maple-river-849",
            "name": "No Face User",
            "voice_passphrase": "my voice phrase test",
            "mpin": "4825",
            "security_question": "Pet name?",
            "security_answer": "Rex",
            "face_image_base64": face_b64,
        },
    )
    assert reg_fail.status_code == 400
    assert reg_fail.json()["detail"] == "No face found in the photo. Please retake it."

    reset_fail = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "face_image_base64": face_b64,
        },
    )
    assert reset_fail.status_code == 400
    assert reset_fail.json()["detail"] == "No face found in the photo. Please retake it."

    with Session(engine) as session:
        assert session.exec(select(UserTable).where(UserTable.username == "nofaceuser1")).first() is None
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.face_image is None
        assert alice.face_embedding is None

    # 2. Stub reporting a valid face -> both store face_embedding & version, leaving face_image=None
    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubFaceAnalyzer(detect_ok=True))

    reg_ok = client.post(
        "/api/register",
        json={
            "username": "validfaceuser1",
            "password": "maple-river-849",
            "name": "Valid Face User",
            "voice_passphrase": "my voice phrase test",
            "mpin": "4825",
            "security_question": "Pet name?",
            "security_answer": "Rex",
            "face_image_base64": face_b64,
        },
    )
    assert reg_ok.status_code == 200
    assert reg_ok.json()["success"] is True

    reset_ok = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "face_image_base64": face_b64,
        },
    )
    assert reset_ok.status_code == 200
    assert reset_ok.json()["success"] is True

    with Session(engine) as session:
        u = session.exec(select(UserTable).where(UserTable.username == "validfaceuser1")).first()
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert u is not None and u.face_embedding is not None and len(u.face_embedding) == 128
        assert u.face_model_version == inference.SFACE_MODEL_VERSION
        assert u.face_image is None
        assert alice.face_embedding is not None and len(alice.face_embedding) == 128
        assert alice.face_model_version == inference.SFACE_MODEL_VERSION
        assert alice.face_image is None


def test_yolo_detector_returns_none_and_process_image_raises_on_no_face():
    class _EmptySession:
        def run(self, *_args, **_kwargs):
            # [1, 5, 1] shape -> transposed to [1, 5] with conf 0.01 < 0.5 threshold
            return [np.array([[[320.0], [320.0], [100.0], [100.0], [0.01]]], dtype=np.float32)]

    detector = inference.YOLOFaceDetector.__new__(inference.YOLOFaceDetector)
    detector.session = _EmptySession()
    detector.input_name = "images"
    detector.output_names = ["output0"]
    detector.conf_threshold = 0.5
    detector.input_size = 640

    img = Image.new("RGB", (64, 64), color=(10, 20, 30))
    assert detector.detect_extract_face(img) is None

    no_face_cls = getattr(inference, "NoFaceDetectedError", None)
    assert no_face_cls is not None
    analyzer = inference.FaceAnalysis.__new__(inference.FaceAnalysis)
    analyzer.yolo = detector
    with pytest.raises(no_face_cls):
        analyzer.process_image(img)
