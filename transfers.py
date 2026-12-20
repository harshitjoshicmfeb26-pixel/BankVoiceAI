import datetime
from typing import Dict

from sqlalchemy import text
from sqlmodel import Session, select

import payment_auth
from models import TransactionTable, UserTable

MAX_IMPS_PER_TX = 200000.0
MAX_IMPS_DAILY_LIMIT = 500000.0
MAX_VOICE_PER_TX = 10000.0
MAX_VOICE_DAILY_LIMIT = 25000.0

_ALLOWED_SOURCE_ACCOUNTS = {
    "savings": "savings_balance",
    "checking": "checking_balance",
}
ALLOWED_AUTH_METHODS = {"face", "face+mpin", "mpin"}


class TransferError(Exception):
    """Domain error raised when a transfer violates business or balance rules."""


class InsufficientFundsError(TransferError):
    """Raised when the sender lacks sufficient funds in the selected account."""


class FaceApprovalNotAllowed(TransferError):
    """Raised when a transfer exceeds face-only limits or rolling cap."""


def _credit_recipient(session: Session, recipient_username: str, amount: float) -> None:
    """Atomically credits the recipient's savings_balance inside the active transaction."""
    res = session.execute(
        text('UPDATE "user" SET savings_balance = savings_balance + :amt WHERE username = :recipient'),
        {"amt": amount, "recipient": recipient_username},
    )
    if res.rowcount != 1:
        raise TransferError("Recipient not found during execution.")


def execute_transfer(
    session: Session,
    sender_username: str,
    recipient_username: str,
    amount: float,
    source_account: str,
    channel: str,
    *,
    auth_method: str,
) -> Dict[str, object]:
    """
    Executes a fund transfer inside a single atomic PostgreSQL transaction:
      1. Locks sender and recipient rows with SELECT ... FOR UPDATE.
      2. Re-checks per-tx and daily limits (and face-only rolling cap if auth_method=='face') under the lock.
      3. Debits sender with a conditional UPDATE ... WHERE balance >= amount RETURNING.
      4. Credits recipient's savings_balance.
      5. Inserts debit and credit TransactionTable rows (writing auth_method on sender's debit row).
      6. Commits once, or rolls back completely on any error.
    """
    sender_clean = (sender_username or "").lower().strip()
    recipient_clean = (recipient_username or "").lower().strip()
    source = (source_account or "").lower().strip()
    channel_norm = (channel or "web").lower().strip()
    auth_method_norm = (auth_method or "").lower().strip()

    if sender_clean == recipient_clean:
        raise TransferError("Cannot transfer money to yourself.")
    if amount <= 0:
        raise TransferError("Transfer amount must be positive.")
    if source not in _ALLOWED_SOURCE_ACCOUNTS:
        raise TransferError("Invalid source account. Choose savings or checking.")
    if auth_method_norm not in ALLOWED_AUTH_METHODS:
        raise TransferError("Invalid authorization method.")

    try:
        # 1. Lock both sender and recipient rows in deterministic sorted username order
        first_uname, second_uname = sorted([sender_clean, recipient_clean])
        first_user = session.exec(
            select(UserTable).where(UserTable.username == first_uname).with_for_update()
        ).first()
        second_user = session.exec(
            select(UserTable).where(UserTable.username == second_uname).with_for_update()
        ).first()
        users_by_name = {u.username: u for u in (first_user, second_user) if u is not None}

        sender = users_by_name.get(sender_clean)
        if not sender:
            raise TransferError("Sender not found.")

        recipient = users_by_name.get(recipient_clean)
        if not recipient:
            raise TransferError(
                "Recipient not found during execution." if channel_norm == "voice" else "Recipient not found."
            )

        # 2. Re-check channel limits after acquiring the sender row lock
        today_prefix = datetime.datetime.now().strftime("%Y-%m-%d")
        recent_debits = session.exec(
            select(TransactionTable).where(
                TransactionTable.username == sender_clean,
                TransactionTable.type.ilike("debit"),
                TransactionTable.date.like(f"{today_prefix}%"),
            )
        ).all()

        if channel_norm == "voice":
            if amount > MAX_VOICE_PER_TX:
                raise TransferError(
                    "Voice-initiated fund transfers are strictly capped at ₹10,000 per transaction."
                )
            voice_spent = sum(
                t.amount
                for t in recent_debits
                if (t.channel and t.channel.lower() == "voice")
                or ("(via voice)" in (t.description or "").lower())
            )
            if voice_spent + amount > MAX_VOICE_DAILY_LIMIT:
                remaining_quota = max(0.0, MAX_VOICE_DAILY_LIMIT - voice_spent)
                raise TransferError(
                    f"Daily voice transfer limit of ₹25,000 exceeded. Already transferred ₹{voice_spent:,.2f} today. "
                    f"Remaining daily allowance: ₹{remaining_quota:,.2f}."
                )
        else:
            if amount > MAX_IMPS_PER_TX:
                raise TransferError(
                    f"Transfer amount exceeds maximum per-transaction limit of ₹{MAX_IMPS_PER_TX:,.2f}."
                )
            daily_spent = sum(t.amount for t in recent_debits)
            if daily_spent + amount > MAX_IMPS_DAILY_LIMIT:
                remaining = max(0.0, MAX_IMPS_DAILY_LIMIT - daily_spent)
                raise TransferError(
                    f"Daily IMPS transfer limit of ₹{MAX_IMPS_DAILY_LIMIT:,.2f} exceeded. "
                    f"You have already transferred ₹{daily_spent:,.2f} today. "
                    f"Remaining daily allowance: ₹{remaining:,.2f}."
                )

        # 2b. Re-check face-only limits and 24h rolling cap under the sender lock
        if auth_method_norm == "face":
            if amount > float(payment_auth.FACE_ONLY_MAX_PER_TX):
                raise FaceApprovalNotAllowed("MPIN required for this transfer.")
            face_rolling_total = payment_auth.compute_face_only_rolling_total(session, sender_clean)
            if face_rolling_total + amount > float(payment_auth.FACE_ONLY_ROLLING_CAP):
                raise FaceApprovalNotAllowed("MPIN required for this transfer.")

        # 3. Conditional atomic debit (whitelisted column literals only)
        if source == "savings":
            debit_stmt = text(
                'UPDATE "user" SET savings_balance = savings_balance - :amt '
                'WHERE username = :sender AND savings_balance >= :amt '
                'RETURNING savings_balance'
            )
        else:
            debit_stmt = text(
                'UPDATE "user" SET checking_balance = checking_balance - :amt '
                'WHERE username = :sender AND checking_balance >= :amt '
                'RETURNING checking_balance'
            )

        new_balance = session.execute(
            debit_stmt, {"amt": amount, "sender": sender_clean}
        ).scalar_one_or_none()

        if new_balance is None:
            current_balance = getattr(sender, _ALLOWED_SOURCE_ACCOUNTS[source])
            if channel_norm == "voice":
                raise InsufficientFundsError(
                    f"Insufficient funds in your {source} account. Current balance is ₹{current_balance:.2f}."
                )
            acct_label = "Checking" if source == "checking" else "Savings"
            raise InsufficientFundsError(f"Insufficient funds in {acct_label} account.")

        # 4. Credit recipient savings_balance
        _credit_recipient(session, recipient_clean, amount)

        # 5. Insert ledger rows preserving existing per-channel formatting
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        if channel_norm == "voice":
            sender_tx = TransactionTable(
                username=sender_clean,
                date=now_str,
                type="Debit",
                amount=amount,
                description=f"Transfer to {recipient.name} (via Voice)",
                category="Transfers",
                channel="Voice",
                auth_method=auth_method_norm,
            )
            recipient_tx = TransactionTable(
                username=recipient_clean,
                date=now_str,
                type="Credit",
                amount=amount,
                description=f"Received from {sender.name} (via Voice)",
                category="Transfers",
                channel="Voice",
            )
        else:
            sender_tx = TransactionTable(
                username=sender_clean,
                description=f"Transfer to {recipient.name}",
                category="Transfer",
                type="debit",
                amount=amount,
                date=now_str,
                auth_method=auth_method_norm,
            )
            recipient_tx = TransactionTable(
                username=recipient_clean,
                description=f"Transfer from {sender.name}",
                category="Transfer",
                type="credit",
                amount=amount,
                date=now_str,
            )

        session.add(sender_tx)
        session.add(recipient_tx)

        # 6. Single atomic commit
        sender_name = sender.name
        recipient_name = recipient.name
        session.commit()
        tx_id = sender_tx.id
        session.expire_all()

        return {
            "new_balance": float(new_balance),
            "recipient_name": recipient_name,
            "sender_name": sender_name,
            "tx_id": tx_id,
        }
    except Exception:
        session.rollback()
        raise
