from typing import Optional, List

from sqlmodel import SQLModel, Field
from sqlalchemy import BigInteger, CheckConstraint, Column
from pgvector.sqlalchemy import Vector

# Database Models
class UserTable(SQLModel, table=True):
    __tablename__ = "user"
    username: str = Field(primary_key=True, index=True)
    password: str
    name: str
    voice_passphrase: str
    mpin: str = Field(default="0000")
    savings_balance_paise: int = Field(
        default=0,
        sa_column=Column(
            BigInteger,
            CheckConstraint("savings_balance_paise >= 0", name="ck_user_savings_non_negative"),
            nullable=False,
            server_default="0",
        ),
    )
    checking_balance_paise: int = Field(
        default=0,
        sa_column=Column(
            BigInteger,
            CheckConstraint("checking_balance_paise >= 0", name="ck_user_checking_non_negative"),
            nullable=False,
            server_default="0",
        ),
    )
    security_question: Optional[str] = Field(default=None)
    security_answer: Optional[str] = Field(default=None)
    face_image: Optional[str] = Field(default=None)
    face_embedding: Optional[List[float]] = Field(default=None, sa_column=Column(Vector(128)))
    face_model_version: Optional[str] = Field(default=None)
    failed_mpin_attempts: int = Field(default=0)
    mpin_locked_until: Optional[str] = Field(default=None)
    failed_answer_attempts: int = Field(default=0)
    answer_locked_until: Optional[str] = Field(default=None)
    failed_face_attempts: int = Field(default=0)
    face_locked_until: Optional[str] = Field(default=None)


class TransactionTable(SQLModel, table=True):
    __tablename__ = "transaction"
    id: Optional[int] = Field(default=None, primary_key=True)
    username: str = Field(foreign_key="user.username", index=True)
    date: str
    type: str  # 'Debit' or 'Credit'
    amount_paise: int = Field(
        sa_column=Column(
            BigInteger,
            CheckConstraint("amount_paise > 0", name="ck_transaction_amount_positive"),
            nullable=False,
        )
    )
    description: str
    category: str
    channel: str = Field(default="Web")
    auth_method: Optional[str] = Field(default=None)

class FixedDepositTable(SQLModel, table=True):
    __tablename__ = "fixed_deposit"
    id: str = Field(primary_key=True)
    username: str = Field(foreign_key="user.username", index=True)
    principal_amount_paise: int = Field(
        sa_column=Column(
            BigInteger,
            CheckConstraint("principal_amount_paise >= 0", name="ck_fd_principal_non_negative"),
            nullable=False,
        )
    )
    interest_rate: str
    tenure: str
    booking_date: str
    maturity_date: str
    status: str


class BankKnowledgeChunk(SQLModel, table=True):
    __tablename__ = "bank_knowledge_chunk"
    id: Optional[int] = Field(default=None, primary_key=True)
    doc_id: str = Field(index=True)
    category: str = Field(index=True)
    title: str
    content_en: str
    content_hi: str
    content_mr: str
    keywords: str = Field(index=True)
    last_updated: Optional[str] = Field(default=None)
    embedding: Optional[List[float]] = Field(default=None, sa_column=Column(Vector(384)))
