"""Model manager — loads Whisper and NLLB once at startup."""
from typing import Optional

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from app.config import settings


class ModelManager:
    def __init__(self):
        self.whisper_processor: Optional[WhisperProcessor] = None
        self.whisper_model: Optional[WhisperForConditionalGeneration] = None
        self.nllb_tokenizer: Optional[AutoTokenizer] = None
        self.nllb_model: Optional[AutoModelForSeq2SeqLM] = None
        self.device: Optional[torch.device] = None
        self._loaded: bool = False

    def _resolve_device(self) -> torch.device:
        if settings.DEVICE == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if settings.DEVICE == "cpu":
            return torch.device("cpu")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_all(self):
        if self._loaded:
            return

        self.device = self._resolve_device()
        token = settings.HF_TOKEN or None

        print(f"  Loading Whisper from {settings.WHISPER_MODEL_ID}...")
        self.whisper_processor = WhisperProcessor.from_pretrained(
            settings.WHISPER_MODEL_ID, token=token
        )
        self.whisper_model = WhisperForConditionalGeneration.from_pretrained(
            settings.WHISPER_MODEL_ID, token=token
        ).to(self.device)
        self.whisper_model.eval()

        print(f"  Loading NLLB from {settings.NLLB_MODEL_ID}...")
        self.nllb_tokenizer = AutoTokenizer.from_pretrained(
            settings.NLLB_MODEL_ID, token=token
        )
        self.nllb_model = AutoModelForSeq2SeqLM.from_pretrained(
            settings.NLLB_MODEL_ID, token=token
        ).to(self.device)
        self.nllb_model.eval()

        self._loaded = True

    def unload_all(self):
        self.whisper_processor = None
        self.whisper_model = None
        self.nllb_tokenizer = None
        self.nllb_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = False

    def is_loaded(self) -> bool:
        return self._loaded


model_manager = ModelManager()
