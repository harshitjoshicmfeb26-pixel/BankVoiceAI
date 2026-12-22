import datetime
import logging
import os
from dotenv import load_dotenv
from sqlmodel import SQLModel, create_engine, Session, select
from models import UserTable, TransactionTable, FixedDepositTable, BankKnowledgeChunk

# Load environment variables
load_dotenv()

_db_logger = logging.getLogger("bankvoiceai.db")


# Database Setup
database_url = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/banking")
engine = create_engine(database_url)

# Helper to run migrations & seed data
def init_db():
    from utils import hash_credential
    from sqlalchemy import text, inspect

    # Ensure pgvector extension is enabled on PostgreSQL before creating tables
    if engine.dialect.name == "postgresql":
        try:
            with engine.connect() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
                conn.commit()
        except Exception as vec_err:
            print(f"[DB] Notice on CREATE EXTENSION vector: {vec_err}")

    SQLModel.metadata.create_all(engine)
    
    # Check if 'mpin' column exists in 'user' table, and add it if missing (migration)
    inspector = inspect(engine)
    try:
        # Check if 'embedding' column exists in 'bank_knowledge_chunk' table
        if 'bank_knowledge_chunk' in inspector.get_table_names():
            chunk_columns = [col['name'] for col in inspector.get_columns('bank_knowledge_chunk')]
            if 'embedding' not in chunk_columns:
                with engine.connect() as conn:
                    conn.execute(text("ALTER TABLE bank_knowledge_chunk ADD COLUMN embedding vector(384)"))
                    conn.commit()

        columns = [col['name'] for col in inspector.get_columns('user')]
        user_table_name = '"user"' if engine.dialect.name == 'postgresql' else 'user'
        if 'mpin' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN mpin VARCHAR(255) DEFAULT '0000'"))
                conn.commit()
        if 'security_question' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN security_question VARCHAR(255) DEFAULT NULL"))
                conn.commit()
        if 'security_answer' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN security_answer VARCHAR(255) DEFAULT NULL"))
                conn.commit()
        if 'face_image' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN face_image TEXT DEFAULT NULL"))
                conn.commit()
        if 'failed_mpin_attempts' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN failed_mpin_attempts INTEGER DEFAULT 0 NOT NULL"))
                conn.commit()
        if 'mpin_locked_until' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN mpin_locked_until VARCHAR(40) DEFAULT NULL"))
                conn.commit()
        if 'failed_answer_attempts' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN failed_answer_attempts INTEGER DEFAULT 0 NOT NULL"))
                conn.commit()
        if 'answer_locked_until' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN answer_locked_until VARCHAR(40) DEFAULT NULL"))
                conn.commit()
        if 'failed_face_attempts' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN failed_face_attempts INTEGER DEFAULT 0 NOT NULL"))
                conn.commit()
        if 'face_locked_until' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN face_locked_until VARCHAR(40) DEFAULT NULL"))
                conn.commit()
        if 'face_model_version' not in columns:
            with engine.connect() as conn:
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN face_model_version VARCHAR(64) DEFAULT NULL"))
                conn.commit()
        if 'face_embedding' not in columns:
            with engine.connect() as conn:
                col_type = "vector(128)" if engine.dialect.name == "postgresql" else "TEXT"
                conn.execute(text(f"ALTER TABLE {user_table_name} ADD COLUMN face_embedding {col_type} DEFAULT NULL"))
                conn.commit()
        elif engine.dialect.name == "postgresql":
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
                ).scalar_one_or_none()
                if col_type_str and col_type_str != "vector(128)":
                    cleared_with_emb = conn.execute(
                        text(
                            'SELECT COUNT(*) FROM "user" '
                            "WHERE face_embedding IS NOT NULL OR face_model_version IS NOT NULL"
                        )
                    ).scalar_one()
                    reset_res = conn.execute(
                        text(
                            'UPDATE "user" '
                            "SET face_embedding = NULL, face_model_version = NULL, "
                            "failed_face_attempts = 0, face_locked_until = NULL"
                        )
                    )
                    conn.execute(
                        text('ALTER TABLE "user" ALTER COLUMN face_embedding TYPE vector(128) USING NULL::vector(128)')
                    )
                    conn.commit()
                    msg = (
                        f"Migrated user.face_embedding from {col_type_str} to vector(128); "
                        f"cleared face embeddings for {cleared_with_emb} user(s) "
                        f"({reset_res.rowcount} total user row(s) reset)."
                    )
                    _db_logger.info(msg)
                    print(f"[DB] {msg}")

                
        # Check if 'channel' and 'auth_method' columns exist in 'transaction' table, and add if missing
        tx_columns = [col['name'] for col in inspector.get_columns('transaction')]
        if 'channel' not in tx_columns:
            with engine.connect() as conn:
                conn.execute(text("ALTER TABLE transaction ADD COLUMN channel VARCHAR(255) DEFAULT 'Web'"))
                conn.commit()
        if 'auth_method' not in tx_columns:
            with engine.connect() as conn:
                conn.execute(text("ALTER TABLE transaction ADD COLUMN auth_method VARCHAR(32) DEFAULT NULL"))
                conn.commit()

        kb_columns = [col['name'] for col in inspector.get_columns('bank_knowledge_chunk')]
        if 'last_updated' not in kb_columns:
            with engine.connect() as conn:
                conn.execute(text("ALTER TABLE bank_knowledge_chunk ADD COLUMN last_updated VARCHAR(32) DEFAULT NULL"))
                conn.commit()
                
        # Synchronize PostgreSQL auto-increment sequence for transactions and create append-only audit_event table
        if engine.dialect.name == "postgresql":
            with engine.connect() as conn:
                conn.execute(text("SELECT setval(pg_get_serial_sequence('transaction', 'id'), COALESCE((SELECT MAX(id) FROM transaction), 1))"))
                conn.execute(
                    text(
                        """
                        CREATE TABLE IF NOT EXISTS audit_event (
                            id BIGSERIAL PRIMARY KEY,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                            username VARCHAR(255),
                            event_type VARCHAR(64) NOT NULL,
                            channel VARCHAR(32),
                            client_ip VARCHAR(64),
                            details JSONB NOT NULL DEFAULT '{}'::jsonb
                        )
                        """
                    )
                )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_audit_event_username_created_at "
                        "ON audit_event (username, created_at DESC)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_audit_event_event_type_created_at "
                        "ON audit_event (event_type, created_at DESC)"
                    )
                )
                conn.execute(
                    text(
                        """
                        CREATE OR REPLACE FUNCTION prevent_audit_event_modification()
                        RETURNS TRIGGER AS $$
                        BEGIN
                            RAISE EXCEPTION 'audit_event is append-only: % operations are forbidden', TG_OP;
                        END;
                        $$ LANGUAGE plpgsql
                        """
                    )
                )
                conn.execute(
                    text(
                        """
                        DO $$
                        BEGIN
                            IF NOT EXISTS (
                                SELECT 1 FROM pg_trigger
                                WHERE tgname = 'trg_audit_event_append_only'
                            ) THEN
                                CREATE TRIGGER trg_audit_event_append_only
                                BEFORE UPDATE OR DELETE ON audit_event
                                FOR EACH ROW
                                EXECUTE FUNCTION prevent_audit_event_modification();
                            END IF;
                        END
                        $$;
                        """
                    )
                )
                conn.commit()
    except Exception as e:
        print(f"Migration check/alter warning: {e}")
        
    with Session(engine) as session:
        # Check if database has any seeded users
        user_check = session.exec(select(UserTable)).first()
        if not user_check:
            from money import to_paise

            # Seed 5 Dummy Users (rupee seed constants converted cleanly to integer paise)
            alice = UserTable(
                username="alice",
                password=hash_credential("password123"),
                name="Alice Smith",
                voice_passphrase="my voice is my secure password",
                mpin=hash_credential("1111"),
                savings_balance_paise=to_paise("5420.50", allow_zero=True),
                checking_balance_paise=to_paise("1250.75", allow_zero=True),
                security_question="What is your favorite pet's name?",
                security_answer=hash_credential("Spot")
            )
            bob = UserTable(
                username="bob",
                password=hash_credential("password123"),
                name="Bob Jones",
                voice_passphrase="access code red",
                mpin=hash_credential("2222"),
                savings_balance_paise=to_paise("3200.00", allow_zero=True),
                checking_balance_paise=to_paise("850.00", allow_zero=True),
                security_question="In which city were you born?",
                security_answer=hash_credential("New York")
            )
            charlie = UserTable(
                username="charlie",
                password=hash_credential("password123"),
                name="Charlie Brown",
                voice_passphrase="let me into my account",
                mpin=hash_credential("3333"),
                savings_balance_paise=to_paise("1500.00", allow_zero=True),
                checking_balance_paise=to_paise("400.00", allow_zero=True),
                security_question="What is your favorite book?",
                security_answer=hash_credential("Harry Potter")
            )
            david = UserTable(
                username="david",
                password=hash_credential("password123"),
                name="David Miller",
                voice_passphrase="shield walls up",
                mpin=hash_credential("4444"),
                savings_balance_paise=to_paise("8900.00", allow_zero=True),
                checking_balance_paise=to_paise("3100.00", allow_zero=True),
                security_question="What was the name of your first school?",
                security_answer=hash_credential("Lincoln")
            )
            emma = UserTable(
                username="emma",
                password=hash_credential("password123"),
                name="Emma Watson",
                voice_passphrase="open the nidhivani vault",
                mpin=hash_credential("5555"),
                savings_balance_paise=to_paise("12400.00", allow_zero=True),
                checking_balance_paise=to_paise("4500.00", allow_zero=True),
                security_question="What is your mother's maiden name?",
                security_answer=hash_credential("Smith")
            )
            
            session.add_all([alice, bob, charlie, david, emma])
            session.commit()
            
            # Seed Transactions
            now = datetime.datetime.now()
            tx1 = TransactionTable(username="alice", date=(now - datetime.timedelta(days=1)).strftime("%Y-%m-%d %H:%M"), type="Debit", amount_paise=to_paise("12.50"), description="Starbucks Coffee", category="Food/Drinks")
            tx2 = TransactionTable(username="alice", date=(now - datetime.timedelta(days=2)).strftime("%Y-%m-%d %H:%M"), type="Credit", amount_paise=to_paise("2500.00"), description="Monthly Salary", category="Income")
            tx3 = TransactionTable(username="alice", date=(now - datetime.timedelta(days=3)).strftime("%Y-%m-%d %H:%M"), type="Debit", amount_paise=to_paise("85.20"), description="Shell Gas Station", category="Transport")
            
            tx4 = TransactionTable(username="bob", date=(now - datetime.timedelta(days=1)).strftime("%Y-%m-%d %H:%M"), type="Debit", amount_paise=to_paise("45.00"), description="Trader Joe's", category="Groceries")
            tx5 = TransactionTable(username="charlie", date=(now - datetime.timedelta(days=2)).strftime("%Y-%m-%d %H:%M"), type="Credit", amount_paise=to_paise("150.00"), description="Refund from Amazon", category="Shopping")
            tx6 = TransactionTable(username="david", date=(now - datetime.timedelta(days=4)).strftime("%Y-%m-%d %H:%M"), type="Debit", amount_paise=to_paise("120.00"), description="Gym Membership", category="Health")
            tx7 = TransactionTable(username="emma", date=(now - datetime.timedelta(days=3)).strftime("%Y-%m-%d %H:%M"), type="Credit", amount_paise=to_paise("4500.00"), description="Dividend Payout", category="Investments")
            
            session.add_all([tx1, tx2, tx3, tx4, tx5, tx6, tx7])
            session.commit()
            
            # Seed Fixed Deposits
            fd1 = FixedDepositTable(id="FD-9842", username="alice", principal_amount_paise=to_paise("10000.00"), interest_rate="6.5% p.a.", tenure="24 months", booking_date="2025-10-15", maturity_date="2027-10-15", status="Active")
            fd2 = FixedDepositTable(id="FD-1120", username="bob", principal_amount_paise=to_paise("5000.00"), interest_rate="5.8% p.a.", tenure="12 months", booking_date="2026-01-10", maturity_date="2027-01-10", status="Active")
            fd3 = FixedDepositTable(id="FD-3040", username="david", principal_amount_paise=to_paise("25000.00"), interest_rate="7.0% p.a.", tenure="36 months", booking_date="2024-05-12", maturity_date="2027-05-12", status="Active")
            
            session.add_all([fd1, fd2, fd3])
            session.commit()
        else:
            # Ensure seeded users have their proper MPINs if they were migrated with default
            updates = {
                "alice": "1111",
                "bob": "2222",
                "charlie": "3333",
                "david": "4444",
                "emma": "5555"
            }
            has_updates = False
            for username, default_mpin in updates.items():
                user = session.exec(select(UserTable).where(UserTable.username == username)).first()
                if user and (user.mpin is None or user.mpin == "0000"):
                    user.mpin = hash_credential(default_mpin)
                    session.add(user)
                    has_updates = True
            if has_updates:
                session.commit()

        # Initialize and seed RAG knowledge base table if needed
        from rag_service import init_knowledge_base
        init_knowledge_base()

# Session Dependency injection helper for endpoints
def get_db_session():
    with Session(engine) as session:
        yield session
