import logging
import time
from typing import Optional
from fastapi import APIRouter, HTTPException, Depends
from sqlmodel import Session, select

from database import get_db_session
from models import UserTable, TransactionTable
from money import paise_to_rupees_decimal
from utils import get_user_current_state, get_current_user

router = APIRouter()
_perf_logger = logging.getLogger("bankvoiceai.perf")

@router.get("/api/transactions")
async def transactions_endpoint(
    username: str,
    limit: Optional[int] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user)
):
    t0 = time.perf_counter()
    username = username.lower().strip()
    if username != current_user:
        raise HTTPException(status_code=403, detail="Forbidden: You can only view transactions for your own account.")
    try:
        query = select(TransactionTable).where(TransactionTable.username == username).order_by(TransactionTable.date.desc())
        
        if start_date:
            query = query.where(TransactionTable.date >= start_date)
        if end_date:
            if len(end_date) == 10:
                query = query.where(TransactionTable.date <= f"{end_date} 23:59")
            else:
                query = query.where(TransactionTable.date <= end_date)
                
        if limit:
            query = query.limit(limit)
            
        txs = session.exec(query).all()
        rows = [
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
        _perf_logger.debug(
            "GET /api/transactions user='%s' rows=%d elapsed_ms=%.2f",
            username,
            len(rows),
            (time.perf_counter() - t0) * 1000.0,
        )
        return rows
    except Exception:
        logging.exception("Error fetching transactions for user '%s'", username)
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")

@router.get("/api/state")
async def state_endpoint(
    username: str, 
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user)
):
    t0 = time.perf_counter()
    username = username.lower().strip()
    if username != current_user:
        raise HTTPException(status_code=403, detail="Forbidden: You can only view account state for your own account.")
    try:
        state = get_user_current_state(username, session)
        _perf_logger.debug(
            "GET /api/state user='%s' txs=%d fds=%d elapsed_ms=%.2f",
            username,
            len(state.get("transactions", [])),
            len(state.get("fixed_deposits", [])),
            (time.perf_counter() - t0) * 1000.0,
        )
        return state
    except HTTPException as he:
        raise he
    except Exception:
        logging.exception("Error fetching state for user '%s'", username)
        raise HTTPException(status_code=500, detail="Something went wrong. Please try again.")

@router.get("/api/users")
async def get_users_endpoint(
    exclude: Optional[str] = None, 
    session: Session = Depends(get_db_session),
    current_user: str = Depends(get_current_user)
):
    users = session.exec(select(UserTable)).all()
    return [
        {"username": u.username, "name": u.name}
        for u in users
        if not exclude or u.username != exclude.lower().strip()
    ]
