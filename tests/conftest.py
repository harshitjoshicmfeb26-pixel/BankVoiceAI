import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine.url import make_url

# Ensure repository root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _resolve_test_database_url() -> str:
    """
    Resolve an isolated *_test PostgreSQL URL before importing any app modules.
    Priority:
      1. TEST_DATABASE_URL env var (if set)
      2. Explicitly exported DATABASE_URL env var (if set before pytest starts)
      3. Local .env host/credentials redirected to '<db>_test'
      4. Default 'postgresql://postgres:postgres@localhost:5432/banking_test'
    """
    if "TEST_DATABASE_URL" in os.environ:
        return os.environ["TEST_DATABASE_URL"].strip()

    if "DATABASE_URL" in os.environ:
        return os.environ["DATABASE_URL"].strip()

    env_path = ROOT_DIR / ".env"
    if env_path.exists():
        env_vals = dotenv_values(env_path)
        raw_local_url = env_vals.get("DATABASE_URL")
        if raw_local_url:
            parsed = make_url(raw_local_url)
            if parsed.drivername.startswith("postgresql") and parsed.database:
                test_db_name = parsed.database if parsed.database.endswith("_test") else f"{parsed.database}_test"
                return parsed.set(database=test_db_name).render_as_string(hide_password=False)

    return "postgresql://postgres:postgres@localhost:5432/banking_test"


TEST_DB_URL = _resolve_test_database_url()
_parsed_url = make_url(TEST_DB_URL)
_db_name = _parsed_url.database or ""

if not _db_name.endswith("_test"):
    pytest.exit(
        f"ABORTED: Test DATABASE_URL database name '{_db_name}' must end with '_test' "
        f"to protect non-test databases.",
        returncode=1,
    )

# Configure isolated test environment BEFORE importing any app module
os.environ["DATABASE_URL"] = TEST_DB_URL
os.environ["GEMINI_API_KEY"] = ""
os.environ["GOOGLE_API_KEY"] = ""
if "REDIS_URL" not in os.environ:
    os.environ["REDIS_URL"] = ""
if not os.environ.get("JWT_SECRET"):
    os.environ["JWT_SECRET"] = "pytest-isolated-jwt-secret-key-not-for-production-use-0123456789"


def _ensure_test_database_and_pgvector() -> None:
    admin_url = _parsed_url.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :name"),
            {"name": _db_name},
        ).scalar()
        if not exists:
            safe_ident = _db_name.replace('"', '""')
            conn.execute(text(f'CREATE DATABASE "{safe_ident}"'))
    admin_engine.dispose()

    test_engine = create_engine(TEST_DB_URL, isolation_level="AUTOCOMMIT")
    with test_engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
    test_engine.dispose()


_ensure_test_database_and_pgvector()


def _install_offline_llm_stub() -> None:
    """
    Prevent langchain_google_genai.ChatGoogleGenerativeAI from failing import-time
    validation when GEMINI_API_KEY='' or making outbound Gemini API calls.
    """
    import langchain_google_genai

    class _DummyChatGoogleGenerativeAI:
        def __init__(self, *args, **kwargs):
            self.model = kwargs.get("model", "stub")

        def bind_tools(self, tools):
            return self

        def with_fallbacks(self, fallbacks):
            return self

        def invoke(self, *args, **kwargs):
            raise RuntimeError("Offline test stub: real Gemini LLM calls are disabled in tests.")

    langchain_google_genai.ChatGoogleGenerativeAI = _DummyChatGoogleGenerativeAI


_install_offline_llm_stub()

# Safe to import application modules now
from sqlalchemy import inspect as sa_inspect  # noqa: E402
import main as app_main  # noqa: E402
import agents_graph  # noqa: E402
from database import engine, init_db  # noqa: E402
from scripts.migrate_7a_paise import migrate_paise  # noqa: E402
from scripts.migrate_8_drop_voice_passphrase import drop_voice_passphrase_column  # noqa: E402
from state_store import get_state_store  # noqa: E402

assert (engine.url.database or "").endswith("_test"), "Refusing to run tests on non-_test database"

# Upgrade pre-existing test schema cleanly if it still has legacy float money columns or voice_passphrase
if "user" in sa_inspect(engine).get_table_names():
    _test_user_cols = {c["name"] for c in sa_inspect(engine).get_columns("user")}
    if "savings_balance" in _test_user_cols and "savings_balance_paise" not in _test_user_cols:
        migrate_paise(engine)
    if "voice_passphrase" in _test_user_cols:
        drop_voice_passphrase_column(engine)

# Initialize schema, pgvector embeddings, and seed data once for the test DB
init_db()


@pytest.fixture(autouse=True)
def clean_test_state():
    """Reset mutable user/ledger tables and state store before each test."""
    assert (engine.url.database or "").endswith("_test")
    get_state_store().clear_all()
    agents_graph._primary_breaker.reset()

    with engine.begin() as conn:
        conn.execute(text('TRUNCATE TABLE audit_event, transaction, fixed_deposit, "user" RESTART IDENTITY CASCADE'))
    init_db()

    yield

    get_state_store().clear_all()
    agents_graph._primary_breaker.reset()


@pytest.fixture()
def client():
    with TestClient(app_main.app) as test_client:
        yield test_client
