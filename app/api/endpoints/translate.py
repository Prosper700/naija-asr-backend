"""Translate endpoint — POST /api/translate."""
from fastapi import APIRouter, HTTPException

from app.schemas.translate import TranslateRequest, TranslateResponse
from app.services.nllb_service import nllb_service

router = APIRouter()


@router.post("/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest):
    """Translate text from one language to another."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text cannot be empty")

    if req.source_language == req.target_language:
        return TranslateResponse(
            translation=req.text,
            source_language=req.source_language,
            target_language=req.target_language,
        )

    try:
        translation = nllb_service.translate(
            text=req.text,
            source_language=req.source_language.value,
            target_language=req.target_language.value,
        )
        return TranslateResponse(
            translation=translation,
            source_language=req.source_language,
            target_language=req.target_language,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation failed: {e}")
