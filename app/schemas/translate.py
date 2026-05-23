"""Schemas for the translate endpoint."""
from pydantic import BaseModel, Field

from app.schemas.transcribe import Language


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to translate")
    source_language: Language = Field(..., description="Language of the input text")
    target_language: Language = Field(..., description="Target translation language")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Na san shugaban dalibai maza na makarantar",
                    "source_language": "hausa",
                    "target_language": "english",
                }
            ]
        }
    }


class TranslateResponse(BaseModel):
    translation: str = Field(..., description="Translated text")
    source_language: Language
    target_language: Language
