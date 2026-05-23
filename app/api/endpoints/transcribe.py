"""Transcribe endpoint — POST /api/transcribe."""
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas.transcribe import TranscribeResponse, Language
from app.services.whisper_service import whisper_service

router = APIRouter()


@router.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    audio: UploadFile = File(..., description="Audio file (wav, mp3, m4a, webm)"),
    language: Language = Form(..., description="Language of the audio"),
):
    """Transcribe audio to text in the same language."""
    allowed_prefixes = ("audio/", "video/", "application/octet-stream")
    if audio.content_type and not audio.content_type.startswith(allowed_prefixes):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid content type: {audio.content_type}",
        )

    try:
        audio_bytes = await audio.read()
        transcription = whisper_service.transcribe(audio_bytes, language.value)
        return TranscribeResponse(
            transcription=transcription,
            language=language,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")
