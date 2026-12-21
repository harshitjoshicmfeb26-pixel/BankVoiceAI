import datetime
from typing import Dict

from sqlalchemy import text
from sqlmodel import Session, select

import payment_auth
from models import TransactionTable, UserTable
from money import paise_to_rupees_str

MAX_IMPS_PER_TX_PAISE = 20_000_000       # ₹2,00,000.00
MAX_IMPS_DAILY_LIMIT_PAISE = 50_000_000  # ₹5,00,000.00
MAX_VOICE_PER_TX_PAISE = 1_000_000       # ₹10,000.00
MAX_VOICE_DAILY_LIMIT_PAISE = 2_500_000  # ₹25,000.00

_ALLOWED_SOURCE_ACCOUNTS = {
    "savings": "savings_balance_paise",
    "checking": "checking_balance_paise",
}
ALLOWED_AUTH_METHODS = {"face", "face+mpin", "mpin"}


class TransferError(Exception):
    """Domain error raised when a transfer violates business or balance rules."""


class InsufficientFundsError(TransferError):
    """Raised when the sender lacks sufficient funds in the selected account."""


class FaceApprovalNotAllowed(TransferError):
    """Raised when a transfer exceeds face-only limits or rolling cap."""


def _credit_recipient(session: Session, recipient_username: str, amount_paise: int) -> None:
    """Atomically credits the recipient's savings_balance_paise inside the active transaction."""
    res = session.execute(
        text(
            'UPDATE "user" SET savings_balance_paise = savings_balance_paise + :amt '
            "WHERE username = :recipient"
        ),
        {"amt": amount_paise, "recipient": recipient_username},
    )
    if res.rowcount != 1:
        raise TransferError("Recipient not found during execution.")


def execute_transfer(
    session: Session,
    sender_username: str,
    recipient_username: str,
    amount_paise: int,
    source_account: str,
    channel: str,
    *,
    auth_method: str,
) -> Dict[str, object]:
    """
    Executes a fund transfer inside a single atomic PostgreSQL transaction using integer paise:
      1. Locks sender and recipient rows with SELECT ... FOR UPDATE.
      2. Re-checks per-tx and daily limits (and face-only rolling cap if auth_method=='face') under the lock.
      3. Debits sender with a conditional UPDATE ... WHERE balance_paise >= amount_paise RETURNING.
      4. Credits recipient's savings_balance_paise.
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
    if not isinstance(amount_paise, int) or isinstance(amount_paise, bool) or amount_paise <= 0:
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
            if amount_paise > MAX_VOICE_PER_TX_PAISE:
                raise TransferError(
                    f"Voice-initiated fund transfers are strictly capped at "
                    f"{paise_to_rupees_str(MAX_VOICE_PER_TX_PAISE, strip_whole_decimals=True)} per transaction."
                )
            voice_spent_paise = sum(
                int(t.amount_paise)
                for t in recent_debits
                if (t.channel and t.channel.lower() == "voice")
                or ("(via voice)" in (t.description or "").lower())
            )
            if voice_spent_paise + amount_paise > MAX_VOICE_DAILY_LIMIT_PAISE:
                remaining_paise = max(0, MAX_VOICE_DAILY_LIMIT_PAISE - voice_spent_paise)
                raise TransferError(
                    f"Daily voice transfer limit of {paise_to_rupees_str(MAX_VOICE_DAILY_LIMIT_PAISE, strip_whole_decimals=True)} exceeded. "
                    f"Already transferred {paise_to_rupees_str(voice_spent_paise)} today. "
                    f"Remaining daily allowance: {paise_to_rupees_str(remaining_paise)}."
                )
        else:
            if amount_paise > MAX_IMPS_PER_TX_PAISE:
                raise TransferError(
                    f"Transfer amount exceeds maximum per-transaction limit of {paise_to_rupees_str(MAX_IMPS_PER_TX_PAISE)}."
                )
            daily_spent_paise = sum(int(t.amount_paise) for t in recent_debits)
            if daily_spent_paise + amount_paise > MAX_IMPS_DAILY_LIMIT_PAISE:
                remaining_paise = max(0, MAX_IMPS_DAILY_LIMIT_PAISE - daily_spent_paise)
                raise TransferError(
                    f"Daily IMPS transfer limit of {paise_to_rupees_str(MAX_IMPS_DAILY_LIMIT_PAISE)} exceeded. "
                    f"You have already transferred {paise_to_rupees_str(daily_spent_paise)} today. "
                    f"Remaining daily allowance: {paise_to_rupees_str(remaining_paise)}."
                )

        # 2b. Re-check face-only limits and 24h rolling cap under the sender lock
        if auth_method_norm == "face":
            if amount_paise > payment_auth.FACE_ONLY_MAX_PER_TX_PAISE:
                raise FaceApprovalNotAllowed("MPIN required for this transfer.")
            face_rolling_total_paise = payment_auth.compute_face_only_rolling_total_paise(session, sender_clean)
            if face_rolling_total_paise + amount_paise > payment_auth.FACE_ONLY_ROLLING_CAP_PAISE:
                raise FaceApprovalNotAllowed("MPIN required for this transfer.")

        # 3. Conditional atomic debit (whitelisted column literals only)
        if source == "savings":
            debit_stmt = text(
                'UPDATE "user" SET savings_balance_paise = savings_balance_paise - :amt '
                'WHERE username = :sender AND savings_balance_paise >= :amt '
                "RETURNING savings_balance_paise"
            )
        else:
            debit_stmt = text(
                'UPDATE "user" SET checking_balance_paise = checking_balance_paise - :amt '
                'WHERE username = :sender AND checking_balance_paise >= :amt '
                "RETURNING checking_balance_paise"
            )

        new_balance_paise = session.execute(
            debit_stmt, {"amt": amount_paise, "sender": sender_clean}
        ).scalar_one_or_none()

        if new_balance_paise is None:
            current_balance_paise = int(getattr(sender, _ALLOWED_SOURCE_ACCOUNTS[source]))
            if channel_norm == "voice":
                raise InsufficientFundsError(
                    f"Insufficient funds in your {source} account. "
                    f"Current balance is {paise_to_rupees_str(current_balance_paise, grouping=False)}."
                )
            acct_label = "Checking" if source == "checking" else "Savings"
            raise InsufficientFundsError(f"Insufficient funds in {acct_label} account.")

        # 4. Credit recipient savings_balance_paise
        _credit_recipient(session, recipient_clean, amount_paise)

        # 5. Insert ledger rows preserving existing per-channel formatting
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        if channel_norm == "voice":
            sender_tx = TransactionTable(
                username=sender_clean,
                date=now_str,
                type="Debit",
                amount_paise=amount_paise,
                description=f"Transfer to {recipient.name} (via Voice)",
                category="Transfers",
                channel="Voice",
                auth_method=auth_method_norm,
            )
            recipient_tx = TransactionTable(
                username=recipient_clean,
                date=now_str,
                type="Credit",
                amount_paise=amount_paise,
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
                amount_paise=amount_paise,
                date=now_str,
                auth_method=auth_method_norm,
            )
            recipient_tx = TransactionTable(
                username=recipient_clean,
                description=f"Transfer from {sender.name}",
                category="Transfer",
                type="credit",
                amount_paise=amount_paise,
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
            "new_balance_paise": int(new_balance_paise),
            "recipient_name": recipient_name,
            "sender_name": sender_name,
            "tx_id": tx_id,
        }
    except Exception:
        session.rollback()
        raise
