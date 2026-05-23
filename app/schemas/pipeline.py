"""Schemas for the pipeline endpoint."""
from pydantic import BaseModel, Field

from app.schemas.transcribe import Language


class PipelineResponse(BaseModel):
    transcription: str = Field(..., description="Transcription in source language")
    translation: str = Field(..., description="Translation in target language")
    source_language: Language
    target_language: Language
