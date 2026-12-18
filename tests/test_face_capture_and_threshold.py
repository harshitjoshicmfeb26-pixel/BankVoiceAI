import base64
import io
import logging
import math

import numpy as np
import pytest
import torch
from PIL import Image
from sqlalchemy import text
from sqlmodel import Session, select

import database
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


def _make_image_b64(color=(120, 140, 160), size=(64, 64)) -> str:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_face_match_threshold_loader_defaults_and_validates(monkeypatch, caplog):
    monkeypatch.delenv("FACE_MATCH_THRESHOLD", raising=False)
    assert utils._load_face_match_threshold() == 0.36

    monkeypatch.setenv("FACE_MATCH_THRESHOLD", "0.52")
    assert utils._load_face_match_threshold() == pytest.approx(0.52)

    for bad_value in ("not-a-float", "0", "1", "-0.2", "1.4", "nan"):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="bankvoiceai.security"):
            monkeypatch.setenv("FACE_MATCH_THRESHOLD", bad_value)
            loaded = utils._load_face_match_threshold()
        assert loaded == 0.36
        assert any("FACE_MATCH_THRESHOLD" in rec.message for rec in caplog.records)


def _login_frames_with_challenge(client, monkeypatch, username: str, frames: list[str]):
    monkeypatch.setattr(auth_router.secrets, "choice", lambda _seq: ("left",))
    ch = client.post("/api/face-challenge", json={"username": username}).json()
    return client.post(
        "/api/face-login",
        json={"username": username, "challenge_id": ch["challenge_id"], "frames": frames},
    )


def test_face_login_uses_configured_threshold(client, monkeypatch):
    enrolled_vec = _unit_vec({0: 1.0})
    # cosine similarity against [1, 0, ...] is 0.6
    live_vec = _unit_vec({0: 0.6, 1: 0.8})
    bright_img = _make_image_b64(color=(120, 140, 160), size=(128, 96))

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.face_embedding = enrolled_vec
        alice.face_model_version = inference.SFACE_MODEL_VERSION
        alice.face_image = None
        alice.failed_face_attempts = 0
        alice.face_locked_until = None
        session.add(alice)
        session.commit()

    class _StubEmbedAnalyzer:
        def __init__(self):
            self.idx = 0

        def analyze_frame(self, _img):
            yaw = 0.01 if self.idx < 3 else 0.28 * auth_router.YAW_SIGN
            self.idx = (self.idx + 1) % 10
            return {"embedding": list(live_vec), "face_box_w": 184, "face_count": 1, "yaw": yaw}

    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _StubEmbedAnalyzer())

    # Below threshold (0.35 <= 0.60) -> passes
    monkeypatch.setattr(utils, "FACE_MATCH_THRESHOLD", 0.35)
    ok_resp = _login_frames_with_challenge(client, monkeypatch, "alice", [bright_img] * 10)
    assert ok_resp.status_code == 200

    # Above similarity (0.75 > 0.60) -> fails 401
    monkeypatch.setattr(utils, "FACE_MATCH_THRESHOLD", 0.75)
    fail_resp = _login_frames_with_challenge(client, monkeypatch, "alice", [bright_img] * 10)
    assert fail_resp.status_code == 401


def test_dark_frame_rejected_without_lockout_or_model_run(client, monkeypatch):
    dark_img = _make_image_b64(color=(10, 10, 10))
    bright_img = _make_image_b64(color=(120, 140, 160))
    enrolled_vec = _unit_vec({0: 1.0})

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.face_embedding = enrolled_vec
        alice.face_model_version = inference.SFACE_MODEL_VERSION
        alice.failed_face_attempts = 0
        alice.face_locked_until = None
        session.add(alice)
        session.commit()

    analyzer_calls = {"count": 0}

    def _forbid_analyzer():
        analyzer_calls["count"] += 1
        raise AssertionError("Model should not run on dark images")

    monkeypatch.setattr(auth_router, "get_face_analyzer", _forbid_analyzer)

    # 1. Face login dark frames (> half dark)
    login_resp = _login_frames_with_challenge(client, monkeypatch, "alice", [dark_img] * 6 + [bright_img] * 4)
    assert login_resp.status_code == 400
    assert login_resp.json()["detail"] == "Image too dark. Please add light and try again."
    assert analyzer_calls["count"] == 0

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.failed_face_attempts == 0

    # 2. Register dark image
    reg_resp = client.post(
        "/api/register",
        json={
            "name": "Dark Tester",
            "username": "darkuser1",
            "password": "password123",
            "mpin": "1234",
            "voice_passphrase": "my voice passphrase here",
            "security_question": "What is your favorite pet's name?",
            "security_answer": "Rex",
            "face_image_base64": dark_img,
        },
    )
    assert reg_resp.status_code == 400
    assert reg_resp.json()["detail"] == "Image too dark. Please add light and try again."
    assert analyzer_calls["count"] == 0

    # 3. Reset-face dark image
    tok_resp = client.post("/api/login", json={"username": "alice", "password": "password123"})
    assert tok_resp.status_code == 200
    token = tok_resp.json()["token"]
    reset_resp = client.post(
        "/api/settings/reset-face",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "username": "alice",
            "security_answer": "Spot",
            "mpin": "1111",
            "face_image_base64": dark_img,
        },
    )
    assert reset_resp.status_code == 400
    assert reset_resp.json()["detail"] == "Image too dark. Please add light and try again."
    assert analyzer_calls["count"] == 0

    # 4. Normal bright image runs analyzer normally
    class _PassAnalyzer:
        def __init__(self):
            self.idx = 0

        def analyze_frame(self, _img):
            yaw = 0.01 if self.idx < 3 else 0.28 * auth_router.YAW_SIGN
            self.idx = (self.idx + 1) % 10
            return {"embedding": list(enrolled_vec), "face_box_w": 160, "face_count": 1, "yaw": yaw}

    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _PassAnalyzer())
    ok_resp = _login_frames_with_challenge(client, monkeypatch, "alice", [bright_img] * 10)
    assert ok_resp.status_code == 200


def test_face_match_log_includes_size_brightness_and_box_width(client, monkeypatch, caplog):
    enrolled_vec = _unit_vec({2: 1.0})
    bright_img = _make_image_b64(color=(150, 150, 150), size=(128, 96))

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        alice.face_embedding = enrolled_vec
        alice.face_model_version = inference.SFACE_MODEL_VERSION
        alice.failed_face_attempts = 0
        alice.face_locked_until = None
        session.add(alice)
        session.commit()

    class _DetailedStubAnalyzer:
        def __init__(self):
            self.idx = 0

        def analyze_frame(self, _img):
            yaw = 0.01 if self.idx < 3 else 0.28 * auth_router.YAW_SIGN
            self.idx = (self.idx + 1) % 10
            return {"embedding": list(enrolled_vec), "face_box_w": 172, "face_count": 1, "yaw": yaw}

    monkeypatch.setattr(auth_router, "get_face_analyzer", lambda: _DetailedStubAnalyzer())
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bankvoiceai.face"):
        resp = _login_frames_with_challenge(client, monkeypatch, "alice", [bright_img] * 10)
    assert resp.status_code == 200

    match_logs = [rec.message for rec in caplog.records if "1:1 face liveness" in rec.message]
    assert len(match_logs) == 1
    line = match_logs[0]
    assert "size=128x96" in line
    assert "brightness=150.0" in line
    assert "face_box_w=172" in line
    assert "outcome=pass" in line


def test_face_analysis_embed_optionally_returns_box_width():
    class _DummyYolo:
        def detect_extract_face(self, image_pil, expand_ratio=0.0):
            return image_pil.crop((10, 10, 150, 170))  # width = 140

    class _DummyModel:
        def __call__(self, _tensor):
            vec = torch.zeros((1, 512), dtype=torch.float32)
            vec[0, 0] = 1.0
            return vec

    analyzer = inference.FaceAnalysis.__new__(inference.FaceAnalysis)
    analyzer.yolo = _DummyYolo()
    analyzer.model = _DummyModel()
    analyzer.device = "cpu"
    analyzer.transform = lambda crop: torch.from_numpy(np.zeros((3, 224, 224), dtype=np.float32))

    img = Image.new("RGB", (300, 300), color=(120, 120, 120))
    vec_only = analyzer.embed(img)
    assert isinstance(vec_only, list)
    assert len(vec_only) == 512

    vec, box_w = analyzer.embed(img, return_box_width=True)
    assert vec == vec_only
    assert box_w == 140


def test_app_uses_sface_and_never_loads_legacy_face_analysis(monkeypatch):
    constructed = []

    class _StubSFace:
        def __init__(self):
            constructed.append("SFaceAnalysis")

    def _forbid_legacy(*_args, **_kwargs):
        raise AssertionError("Legacy FaceAnalysis must never be loaded by app")

    monkeypatch.setattr(inference, "SFaceAnalysis", _StubSFace)
    monkeypatch.setattr(inference.FaceAnalysis, "__init__", _forbid_legacy)
    monkeypatch.setattr(auth_router, "face_analyzer", None)

    analyzer = auth_router.get_face_analyzer()
    assert isinstance(analyzer, _StubSFace)
    assert constructed == ["SFaceAnalysis"]


def test_sface_analysis_returns_128d_unit_vector_and_raises_on_no_face(monkeypatch):
    class _StubDetector:
        def __init__(self, faces):
            self.faces = faces
            self.input_sizes = []

        def setInputSize(self, size):
            self.input_sizes.append(size)

        def detect(self, _bgr):
            return 1, self.faces

    class _StubRecognizer:
        def alignCrop(self, _bgr, _face):
            return np.zeros((112, 112, 3), dtype=np.uint8)

        def feature(self, _aligned):
            vec = np.zeros((1, 128), dtype=np.float32)
            vec[0, 0] = 3.0
            vec[0, 1] = 4.0
            return vec

    import threading

    sface = inference.SFaceAnalysis.__new__(inference.SFaceAnalysis)
    sface._lock = threading.Lock()
    sface.recognizer = _StubRecognizer()
    # Two faces: second box (width 90, height 100) is larger than first (width 40, height 40)
    faces = np.array(
        [
            [10.0, 10.0, 40.0, 40.0] + [0.0] * 10 + [0.95],
            [50.0, 50.0, 90.0, 100.0] + [0.0] * 10 + [0.92],
        ],
        dtype=np.float32,
    )
    sface.detector = _StubDetector(faces)

    img = Image.new("RGB", (640, 480), color=(120, 130, 140))
    emb, box_w = sface.embed(img, return_box_width=True)
    assert sface.detector.input_sizes[-1] == (640, 480)
    assert len(emb) == 128
    assert math.isclose(emb[0], 0.6, abs_tol=1e-5)
    assert math.isclose(emb[1], 0.8, abs_tol=1e-5)
    assert math.isclose(sum(v * v for v in emb), 1.0, abs_tol=1e-5)
    assert box_w == 90

    sface.detector = _StubDetector(None)
    with pytest.raises(inference.NoFaceDetectedError):
        sface.embed(img)


def test_init_db_migrates_512d_face_embedding_column_to_128d_and_clears_users(caplog):
    assert engine.dialect.name == "postgresql"
    legacy_vec = "[" + ",".join(["0.0"] * 511 + ["1.0"]) + "]"

    with engine.connect() as conn:
        conn.execute(text('UPDATE "user" SET face_embedding = NULL, face_model_version = NULL'))
        conn.execute(text('ALTER TABLE "user" ALTER COLUMN face_embedding TYPE vector(512) USING NULL::vector(512)'))
        conn.execute(
            text(
                'UPDATE "user" SET face_embedding = CAST(:v AS vector(512)), '
                "face_model_version = 'Face_Recognition@89cf83c08cbc', "
                "failed_face_attempts = 3, face_locked_until = '2099-01-01T00:00:00+00:00', "
                "face_image = 'keep-me-marker' "
                "WHERE username = 'alice'"
            ),
            {"v": legacy_vec},
        )
        conn.commit()

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="bankvoiceai.db"):
        database.init_db()

    with engine.connect() as conn:
        col_type_str = conn.execute(
            text(
                "SELECT format_type(a.atttypid, a.atttypmod) "
                "FROM pg_attribute a "
                "JOIN pg_class c ON a.attrelid = c.oid "
                "JOIN pg_namespace n ON c.relnamespace = n.oid "
                "WHERE c.relname = 'user' AND a.attname = 'face_embedding' "
                "AND a.attnum > 0 AND NOT a.attisdropped "
                "AND n.nspname = current_schema()"
            )
        ).scalar_one()
    assert col_type_str == "vector(128)"

    with Session(engine) as session:
        alice = session.exec(select(UserTable).where(UserTable.username == "alice")).first()
        assert alice.face_embedding is None
        assert alice.face_model_version is None
        assert alice.failed_face_attempts == 0
        assert alice.face_locked_until is None
        assert alice.face_image == "keep-me-marker"

    assert any("cleared face embeddings for 1 user(s)" in rec.message for rec in caplog.records)

