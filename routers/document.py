import base64
import logging
from fastapi import APIRouter, HTTPException, Form, Response

router = APIRouter()

@router.post("/api/download-pdf")
async def download_pdf(data: str = Form(...), filename: str = Form(...)):
    try:
        pdf_bytes = base64.b64decode(data)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
    except Exception:
        logging.exception("Failed to decode PDF payload for file '%s'", filename)
        raise HTTPException(status_code=400, detail="Invalid PDF data.")
