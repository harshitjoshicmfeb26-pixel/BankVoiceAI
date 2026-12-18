"""
Backfill raw user.face_image photos into 128-dim pgvector face_embedding vectors.

Usage:
    python scripts/backfill_face_embeddings.py           # Dry run (default; writes nothing)
    python scripts/backfill_face_embeddings.py --apply   # Convert and clear face_image
"""

import argparse
import base64
import io
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from PIL import Image
from sqlmodel import Session, select

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from database import engine, init_db  # noqa: E402
from inference import SFACE_MODEL_VERSION, NoFaceDetectedError  # noqa: E402
from models import UserTable  # noqa: E402


def _decode_b64_image(raw_b64: str) -> Image.Image:
    if not raw_b64 or not isinstance(raw_b64, str):
        raise ValueError("Empty image")
    payload = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
    if not payload.strip():
        raise ValueError("Empty image")
    img_bytes = base64.b64decode(payload, validate=True)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def run_backfill(
    apply: bool = False,
    session: Optional[Session] = None,
    analyzer=None,
) -> dict:
    """
    Scan users with a stored face_image and missing/outdated face_embedding.
    Returns summary counters and the list of usernames whose photo lacked a face or was invalid.
    """
    print(
        "WARNING: Running with --apply permanently clears user.face_image photos. "
        "Please take a database backup before running --apply.",
        flush=True,
    )
    mode_label = "APPLY" if apply else "DRY RUN"

    owns_session = session is None
    if owns_session:
        init_db()
        session = Session(engine)

    converted = 0
    no_face_users: list[str] = []
    invalid_image_users: list[str] = []

    try:
        candidates = session.exec(
            select(UserTable)
            .where(UserTable.face_image.is_not(None))
            .where(
                (UserTable.face_embedding.is_(None))
                | (UserTable.face_model_version.is_(None))
                | (UserTable.face_model_version != SFACE_MODEL_VERSION)
            )
            .order_by(UserTable.username)
        ).all()

        print(f"[{mode_label}] Found {len(candidates)} user(s) needing face embedding backfill.")

        for user in candidates:
            try:
                img = _decode_b64_image(user.face_image)
            except Exception as exc:
                invalid_image_users.append(user.username)
                print(
                    f"[{mode_label}] {user.username}: INVALID IMAGE ({exc.__class__.__name__}) "
                    f"- {'cleared face_image (must re-enrol)' if apply else 'would clear face_image (must re-enrol)'}"
                )
                if apply:
                    user.face_image = None
                    session.add(user)
                    session.commit()
                continue

            if analyzer is None:
                from routers.auth import get_face_analyzer
                analyzer = get_face_analyzer()

            try:
                embedding = analyzer.embed(img)
            except NoFaceDetectedError:
                no_face_users.append(user.username)
                print(
                    f"[{mode_label}] {user.username}: NO FACE DETECTED "
                    f"- {'cleared face_image (must re-enrol)' if apply else 'would clear face_image (must re-enrol)'}"
                )
                if apply:
                    user.face_image = None
                    session.add(user)
                    session.commit()
                continue

            converted += 1
            if apply:
                user.face_embedding = embedding
                user.face_model_version = SFACE_MODEL_VERSION
                user.face_image = None
                session.add(user)
                session.commit()
                print(f"[{mode_label}] {user.username}: converted to {SFACE_MODEL_VERSION} and cleared face_image.")
            else:
                print(f"[{mode_label}] {user.username}: would store {SFACE_MODEL_VERSION} embedding and clear face_image.")

        summary = {
            "apply": apply,
            "converted": converted,
            "no_face": len(no_face_users),
            "invalid_image": len(invalid_image_users),
            "no_face_users": no_face_users,
            "invalid_image_users": invalid_image_users,
        }
        print(
            f"[{mode_label}] Summary: converted={summary['converted']}, "
            f"no_face={summary['no_face']}, invalid_image={summary['invalid_image']}"
        )
        if no_face_users or invalid_image_users:
            flagged = ", ".join(no_face_users + invalid_image_users)
            print(f"[{mode_label}] Users needing re-enrolment: {flagged}")
        return summary
    finally:
        if owns_session:
            session.close()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill UserTable.face_image into pgvector face embeddings.")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write embeddings and clear raw face_image values in the database.",
    )
    args = parser.parse_args(argv)
    run_backfill(apply=args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
