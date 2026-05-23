"""Application settings loaded from environment variables."""
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    APP_NAME: str = "Naija ASR Backend"
    DEBUG: bool = False

    WHISPER_MODEL_ID: str = "codeLumi/whisper-naija-v3b"
    NLLB_MODEL_ID: str = "facebook/nllb-200-distilled-1.3B"
    HF_TOKEN: str = ""

    DEVICE: str = "auto"
    SAMPLE_RATE: int = 16000
    MAX_AUDIO_DURATION: int = 30
    NUM_BEAMS: int = 5
    MAX_LENGTH: int = 448

    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:8081",
        "http://localhost:19006",
        "*",
    ]


settings = Settings()
