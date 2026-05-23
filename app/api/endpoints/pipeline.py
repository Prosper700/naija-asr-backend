"""Pipeline endpoint — POST /api/pipeline. Audio → text → translation."""
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas.pipeline import PipelineResponse
from app.schemas.transcribe import Language
from app.services.whisper_service import whisper_service
from app.services.nllb_service import nllb_service

router = APIRouter()


@router.post("/pipeline", response_model=PipelineResponse)
async def pipeline(
    audio: UploadFile = File(..., description="Audio file (wav, mp3, m4a, webm)"),
    source_language: Language = Form(..., description="Language of the audio"),
    target_language: Language = Form(Language.ENGLISH, description="Target translation language"),
):
    """Full pipeline: transcribe audio then translate."""
    allowed_prefixes = ("audio/", "video/", "application/octet-stream")
    if audio.content_type and not audio.content_type.startswith(allowed_prefixes):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid content type: {audio.content_type}",
        )

    try:
        audio_bytes = await audio.read()
        transcription = whisper_service.transcribe(audio_bytes, source_language.value)

        if source_language == target_language:
            translation = transcription
        else:
            translation = nllb_service.translate(
                text=transcription,
                source_language=source_language.value,
                target_language=target_language.value,
            )

        return PipelineResponse(
            transcription=transcription,
            translation=translation,
            source_language=source_language,
            target_language=target_language,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {e}")
