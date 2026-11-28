import datetime
from fastapi import APIRouter, HTTPException, Depends
from sqlmodel import Session, select

from database import get_db_session
from models import UserTable, TransactionTable
from schemas import DirectPaymentRequest
from transfers import MAX_IMPS_DAILY_LIMIT, MAX_IMPS_PER_TX, TransferError, execute_transfer

router = APIRouter()

from utils import check_mpin_with_lockout, get_current_user

@router.post("/api/payments/transfer")
async def direct_transfer_endpoint(
    request: DirectPaymentRequest, 
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user)
):
    sender_username = request.username.lower().strip()
    if sender_username != current_user:
        raise HTTPException(status_code=403, detail="Forbidden: You can only transfer money from your own authenticated account.")
    recipient_username = request.recipient_username.lower().strip()
    
    if sender_username == recipient_username:
        raise HTTPException(status_code=400, detail="Cannot transfer money to yourself.")
        
    if request.amount <= 0:
        raise HTTPException(status_code=400, detail="Transfer amount must be positive.")

    # Enforce IMPS limits from banking operations policy
    if request.amount > MAX_IMPS_PER_TX:
        raise HTTPException(
            status_code=400, 
            detail=f"Transfer amount exceeds maximum per-transaction limit of ₹{MAX_IMPS_PER_TX:,.2f}."
        )

    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    recent_txs = session.exec(
        select(TransactionTable).where(
            TransactionTable.username == sender_username,
            TransactionTable.type.ilike("debit"),
            TransactionTable.date.like(f"{today_str}%")
        )
    ).all()
    daily_spent = sum(t.amount for t in recent_txs)
    if daily_spent + request.amount > MAX_IMPS_DAILY_LIMIT:
        remaining = max(0.0, MAX_IMPS_DAILY_LIMIT - daily_spent)
        raise HTTPException(
            status_code=400,
            detail=f"Daily IMPS transfer limit of ₹{MAX_IMPS_DAILY_LIMIT:,.2f} exceeded. You have already transferred ₹{daily_spent:,.2f} today. Remaining daily allowance: ₹{remaining:,.2f}."
        )
        
    sender = session.exec(select(UserTable).where(UserTable.username == sender_username)).first()
    if not sender:
        raise HTTPException(status_code=404, detail="Sender not found.")
        
    recipient = session.exec(select(UserTable).where(UserTable.username == recipient_username)).first()
    if not recipient:
        raise HTTPException(status_code=404, detail="Recipient not found.")
        
    def save_mpin_hash(hashed):
        sender.mpin = hashed
        session.add(sender)
        session.commit()
        
    check_mpin_with_lockout(session, sender, request.mpin, on_success_callback=save_mpin_hash)

    try:
        result = execute_transfer(
            session=session,
            sender_username=sender_username,
            recipient_username=recipient_username,
            amount=request.amount,
            source_account=request.source_account,
            channel="web",
        )
    except TransferError as e:
        raise HTTPException(status_code=400, detail=str(e))

    return {
        "success": True,
        "message": f"Successfully transferred ₹{request.amount:.2f} to {result['recipient_name']}."
    }
