import os
import math
import datetime
import contextvars
import logging
import secrets
import time
from google import genai
from google.genai import types
from dotenv import load_dotenv
from typing import Optional
from sqlmodel import Session, select

import payment_auth
from database import engine
from models import UserTable, TransactionTable, FixedDepositTable
from money import paise_to_rupees_decimal, paise_to_rupees_str, to_paise
from state_store import get_state_store
from transfers import MAX_VOICE_DAILY_LIMIT_PAISE, MAX_VOICE_PER_TX_PAISE
from translations import get_translated_message
from utils import ground_transfer_amount, is_mpin_locked, log_token_usage

_perf_logger = logging.getLogger("bankvoiceai.perf")

# Load environment variables
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Initialize Gemini Client if API key is provided
client = None
if api_key:
    client = genai.Client(api_key=api_key)

# Session context tracking for Gemini synchronous functions
current_user_var = contextvars.ContextVar("current_user", default=None)
# Original user message for the current turn (used for server-side amount grounding)
current_user_message_var = contextvars.ContextVar("current_user_message", default=None)
# Set by send_money when the user's message contains ambiguous/ungrounded transfer amounts
pending_clarification_var = contextvars.ContextVar("pending_clarification", default=None)
# Session language tracking for multilingual tool responses
current_language_var = contextvars.ContextVar("current_language", default="en-in")
# Context variable to hold transactions returned by the last query
last_queried_transactions = contextvars.ContextVar("last_queried_transactions", default=None)


# --- Tools defined for Gemini API (Context Aware) ---

def get_fixed_deposit_details() -> str:
    """
    Fetches details of the customer's current Fixed Deposits (FD), including the principal amount,
    booking date, maturity date, interest rate, and tenure.
    
    Returns:
        A text summary of the Fixed Deposit account details.
    """
    username = current_user_var.get()
    if not username:
        return "Error: User is not authenticated."
        
    t0 = time.perf_counter()
    with Session(engine) as session:
        fds = session.exec(select(FixedDepositTable).where(FixedDepositTable.username == username)).all()
        if not fds:
            return "You do not have any active Fixed Deposits."
        
        fd = fds[0]
        return (
            f"You have an active Fixed Deposit (ID: {fd.id}) of amount "
            f"{paise_to_rupees_str(int(fd.principal_amount_paise), grouping=False)} "
            f"at an interest rate of {fd.interest_rate}. The tenure is {fd.tenure}. "
            f"It was booked on {fd.booking_date} and matures on {fd.maturity_date}."
        )

def get_transaction_history(
    limit: int = 10,
    transaction_type: Optional[str] = None,
    channel: Optional[str] = None,
    other_party: Optional[str] = None
) -> str:
    """
    Retrieves transaction history showing transaction date, amount, description, and type for the currently authenticated user.
    Supports filtering by transaction type ('Credit' or 'Debit'), channel ('Voice' or 'Web'), or a specific recipient/sender's name or username.
    
    Args:
        limit: The maximum number of transactions to retrieve. Defaults to 10.
        transaction_type: Optional filter for transaction type. Must be either 'Credit' or 'Debit' (case-insensitive).
        channel: Optional filter for channel. Must be either 'Voice' or 'Web' (case-insensitive).
        other_party: Optional filter for a specific recipient/sender name or username involved in the transaction (e.g., 'David Miller' or 'Admin'). Case-insensitive.
    """
    query_user = current_user_var.get()
    if not query_user:
        return "Error: User is not authenticated."
        
    t0 = time.perf_counter()
    with Session(engine) as session:
        # Verify authenticated user exists
        db_user = session.exec(select(UserTable).where(UserTable.username == query_user)).first()
        if not db_user:
            return "Error: Authenticated user was not found in the database."

        # Base query - strictly scoped to authenticated user
        query = select(TransactionTable).where(TransactionTable.username == query_user)
        
        # Apply filters in database query if simple
        if transaction_type:
            ttype = transaction_type.strip().capitalize()
            query = query.where(TransactionTable.type == ttype)
            
        if channel:
            chan = channel.strip().capitalize()
            query = query.where(TransactionTable.channel == chan)
            
        # Execute query
        txs = session.exec(query.order_by(TransactionTable.date.desc())).all()
        
        # Post-filter for other_party since it matches against the transaction description (fuzzy search)
        if other_party:
            party = other_party.strip().lower()
            txs = [tx for tx in txs if party in tx.description.lower()]
            
        # Apply limit after filtering
        txs = txs[:limit]
        _perf_logger.debug(
            "Voice get_transaction_history user='%s' rows=%d elapsed_ms=%.2f",
            query_user,
            len(txs),
            (time.perf_counter() - t0) * 1000.0,
        )
        
        # Format the transaction list as a dictionary representation and store it in contextvar
        tx_list = [
            {
                "id": tx.id,
                "date": tx.date,
                "type": tx.type,
                "amount": paise_to_rupees_decimal(int(tx.amount_paise)),
                "description": tx.description,
                "category": tx.category
            }
            for tx in txs
        ]
        last_queried_transactions.set(tx_list)
        
        if not txs:
            filter_desc = []
            if transaction_type: filter_desc.append(f"type '{transaction_type}'")
            if channel: filter_desc.append(f"channel '{channel}'")
            if other_party: filter_desc.append(f"involving '{other_party}'")
            filters_str = " and ".join(filter_desc)
            user_label = "in your history"
            return f"No transactions found matching {filters_str} {user_label}." if filters_str else f"No transactions found {user_label}."
        
        user_label = "in your history"
        table = f"Here are the last {len(txs)} transactions {user_label}:\n\n"
        table += "| Date | Description | Category | Type | Amount |\n"
        table += "| :--- | :--- | :--- | :--- | :--- |\n"
        for tx in txs:
            sign = "+" if tx.type.lower() == "credit" else "-"
            table += f"| {tx.date} | {tx.description} | {tx.category} | {tx.type} | {sign}{paise_to_rupees_str(int(tx.amount_paise), grouping=False)} |\n"
        return table

MAX_VOICE_TX_CAP_PAISE = MAX_VOICE_PER_TX_PAISE
MAX_VOICE_DAILY_CAP_PAISE = MAX_VOICE_DAILY_LIMIT_PAISE

def send_money(recipient: str, amount: float, source_account: str = "savings") -> str:
    """
    Sends or transfers money to another bank customer from a specified source account.
    Enforces voice security caps from transfers.py.
    
    Args:
        recipient: The name or username of the person receiving the money.
        amount: The amount of money to transfer (in rupees). Must be positive.
        source_account: The account to transfer from. Must be either 'savings' or 'checking'. Defaults to 'savings'.
    """
    sender = current_user_var.get()
    if not sender:
        return "Error: Sender is not authenticated."

    try:
        amount_paise = to_paise(amount)
    except ValueError as exc:
        return f"Error: {exc}"

    # Security Rule: Enforce per-transaction voice transfer cap
    if amount_paise > MAX_VOICE_TX_CAP_PAISE:
        return (
            f"Error: Voice-initiated fund transfers are strictly capped at "
            f"{paise_to_rupees_str(MAX_VOICE_TX_CAP_PAISE)} per transaction for fraud protection. "
            f"For transfers exceeding {paise_to_rupees_str(MAX_VOICE_TX_CAP_PAISE, strip_whole_decimals=True)}, "
            f"please use our secure Internet Banking portal or visit your nearest branch."
        )

    source = source_account.lower().strip()
    if source not in ["savings", "checking"]:
        return f"Error: Invalid source account '{source_account}'. Please choose 'savings' or 'checking'."

    raw_user_message = current_user_message_var.get()
    if raw_user_message is not None:
        grounded, found_amounts, ground_reason = ground_transfer_amount(raw_user_message, amount_paise)
        if not grounded:
            clar_box = pending_clarification_var.get()
            clar_payload = {
                "numbers": [str(a) for a in found_amounts],
                "proposed_amount_paise": amount_paise,
                "reason": ground_reason,
            }
            if isinstance(clar_box, dict):
                clar_box.clear()
                clar_box.update(clar_payload)
            else:
                pending_clarification_var.set(clar_payload)
            return (
                "CLARIFICATION_REQUIRED: Could not unambiguously verify the transfer amount "
                "from the user's message. Ask the user to restate a single clear amount and recipient."
            )

    t0 = time.perf_counter()
    with Session(engine) as session:
        try:
            # Query Sender User object
            db_sender = session.exec(select(UserTable).where(UserTable.username == sender)).first()
            if not db_sender:
                return "Error: Sender profile not found in database."

            locked, secs_remaining = is_mpin_locked(db_sender)
            if locked:
                mins_remaining = max(1, math.ceil(secs_remaining / 60))
                return get_translated_message("mpin_locked", current_language_var.get(), minutes=mins_remaining)

            # Security Rule: Enforce daily cumulative voice transfer cap
            today_prefix = datetime.datetime.now().strftime("%Y-%m-%d")
            recent_voice_txs = session.exec(
                select(TransactionTable).where(
                    TransactionTable.username == sender,
                    TransactionTable.type.ilike("debit"),
                    TransactionTable.date.like(f"{today_prefix}%")
                )
            ).all()
            voice_spent_paise = sum(
                int(t.amount_paise) for t in recent_voice_txs
                if (t.channel and t.channel.lower() == "voice") or ("(via voice)" in (t.description or "").lower())
            )
            if voice_spent_paise + amount_paise > MAX_VOICE_DAILY_CAP_PAISE:
                remaining_paise = max(0, MAX_VOICE_DAILY_CAP_PAISE - voice_spent_paise)
                return (
                    f"Error: Daily voice transfer limit of {paise_to_rupees_str(MAX_VOICE_DAILY_CAP_PAISE)} would be exceeded. "
                    f"You have already transferred {paise_to_rupees_str(voice_spent_paise)} via voice today. "
                    f"Your remaining daily voice transfer allowance is {paise_to_rupees_str(remaining_paise)}."
                )

            # Check Balance
            current_balance_paise = int(getattr(db_sender, f"{source}_balance_paise"))
            if current_balance_paise < amount_paise:
                return (
                    f"Error: Insufficient funds in your {source} account. "
                    f"Your current balance is {paise_to_rupees_str(current_balance_paise, grouping=False)}."
                )

            # Resolve Recipient (fuzzy match name or username)
            recipient_clean = recipient.lower().strip()
            all_users = session.exec(select(UserTable)).all()
            
            # If the recipient name contains non-ASCII characters (e.g. Devanagari Hindi/Marathi),
            # use Gemini to dynamically resolve the phonetic/translation match to a database user.
            if client and any(ord(c) > 127 for c in recipient_clean):
                user_list_str = "\n".join([f"- Username: {u.username}, Name: {u.name}" for u in all_users])
                prompt = (
                    f"You are a database entity resolution assistant. The user wants to transfer money to a person.\n"
                    f"Spoken/written recipient name: '{recipient}'\n"
                    f"List of available users in the database:\n"
                    f"{user_list_str}\n\n"
                    f"Find the database user whose username or name matches the spoken recipient name (which may be in a different language/script like Hindi, Marathi, Devanagari, or phonetic English).\n"
                    f"Respond with ONLY the exact username of the matching user. If there is no match, respond with 'None'. Do not write any other text."
                )
                try:
                    response = client.models.generate_content(
                        model='gemini-3.5-flash',
                        contents=prompt
                    )
                    if hasattr(response, "usage_metadata") and response.usage_metadata:
                        usage = {
                            "input_tokens": response.usage_metadata.prompt_token_count,
                            "output_tokens": response.usage_metadata.candidates_token_count,
                            "total_tokens": response.usage_metadata.total_token_count
                        }
                        log_token_usage("Phonetic Entity Resolution (send_money)", usage)
                    resolved_username = response.text.strip().lower()
                    if resolved_username != "none" and resolved_username:
                        # Extract clean username token
                        resolved_username = resolved_username.split()[-1].replace("'", "").replace('"', "")
                        recipient_clean = resolved_username
                except Exception as e:
                    print(f"Error in dynamic recipient resolution: {e}")

            # Find all matching recipients
            matching_recipients = []
            for u in all_users:
                # Check for name/username matching
                if u.username == recipient_clean or u.name.lower() == recipient_clean or recipient_clean in u.name.lower() or recipient_clean in u.username:
                    matching_recipients.append(u)

            if not matching_recipients:
                return f"Error: Recipient '{recipient}' not found in NidhiVani AI database."
                
            if len(matching_recipients) > 1:
                options_str = ", ".join([f"{u.name} (username: {u.username})" for u in matching_recipients])
                return f"Error: Multiple users found matching '{recipient}': {options_str}. Please ask the user to clarify who they want to send money to by stating their full name or username."

            db_recipient = matching_recipients[0]
            if db_recipient.username == sender:
                return "Error: You cannot transfer money to yourself."

            # Store the transaction details in pending state (exact integer paise)
            approval_info = payment_auth.evaluate_approval(session, sender, amount_paise)
            get_state_store().set_pending_transfer(
                sender,
                {
                    "pending_id": secrets.token_urlsafe(16),
                    "created_at": time.time(),
                    "required": approval_info["required"],
                    "reason": approval_info["reason"],
                    "rolling_total_paise": approval_info["rolling_total_paise"],
                    "face_only_max_paise": approval_info["face_only_max_paise"],
                    "face_only_cap_paise": approval_info["face_only_cap_paise"],
                    "recipient_username": db_recipient.username,
                    "recipient_name": db_recipient.name,
                    "amount_paise": amount_paise,
                    "source_account": source,
                    "attempts": 0,
                    "face_failures": 0,
                    "language": current_language_var.get(),
                },
                ttl_seconds=payment_auth.PENDING_TRANSFER_TTL_SECONDS,
            )

            return (
                f"PENDING_CONFIRMATION: A transfer of {paise_to_rupees_str(amount_paise, grouping=False)} "
                f"to {db_recipient.name} from your {source} account is initiated. "
                f"Please ask the user to state or enter their 4-digit MPIN for confirmation."
            )
        except Exception as e:
            return f"Error preparing transfer: {str(e)}"

def get_balance() -> str:
    """
    Checks and retrieves the current bank balances for the authenticated user's accounts 
    (both savings and checking balances).
    
    Returns:
        A text summary showing the savings and checking account balances.
    """
    username = current_user_var.get()
    if not username:
        return "Error: User is not authenticated."
        
    t0 = time.perf_counter()
    with Session(engine) as session:
        db_user = session.exec(select(UserTable).where(UserTable.username == username)).first()
        if not db_user:
            return "Error: User profile not found in database."
        return (
            f"Your account balances are:\n"
            f"- Savings Account: {paise_to_rupees_str(int(db_user.savings_balance_paise), grouping=False)}\n"
            f"- Checking Account: {paise_to_rupees_str(int(db_user.checking_balance_paise), grouping=False)}"
        )


def search_bank_knowledge_base(query: str) -> str:
    """
    Searches the official NidhiVani AI banking knowledge base for authoritative policies,
    interest rates (Savings, Fixed Deposit, Recurring Deposit, Loans), branch locations, 
    IFSC codes, operational timings, transaction limits (IMPS, NEFT, RTGS, voice limits), 
    KYC documents, and cyber fraud reporting helplines (1930).
    
    Args:
        query: The customer's question or search terms regarding bank rules, rates, branches, or policies.
        
    Returns:
        The official, verified banking policy response.
    """
    from rag_service import search_knowledge_base
    active_lang = current_language_var.get() or "en-in"
    result = search_knowledge_base(query, language=active_lang)
    return result["answer"]
