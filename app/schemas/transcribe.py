"""Schemas for the transcribe endpoint."""
from enum import Enum
from pydantic import BaseModel, Field


class Language(str, Enum):
    HAUSA = "hausa"
    YORUBA = "yoruba"
    IGBO = "igbo"
    ENGLISH = "english"


class TranscribeResponse(BaseModel):
    transcription: str = Field(..., description="Transcribed text in source language")
    language: Language = Field(..., description="Source language of the audio")
