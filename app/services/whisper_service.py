"""Whisper ASR service — handles audio transcription."""
import torch

from app.config import settings
from app.core.audio_utils import prepare_audio
from app.core.models import model_manager


class WhisperService:
    def transcribe(self, audio_bytes: bytes, language: str) -> str:
        if not model_manager.is_loaded():
            raise RuntimeError("Models are not loaded")

        audio_array = prepare_audio(audio_bytes)

        inputs = model_manager.whisper_processor(
            audio_array,
            sampling_rate=settings.SAMPLE_RATE,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(model_manager.device)

        with torch.no_grad():
            predicted_ids = model_manager.whisper_model.generate(
                input_features,
                max_length=settings.MAX_LENGTH,
                num_beams=settings.NUM_BEAMS,
            )

        transcription = model_manager.whisper_processor.batch_decode(
            predicted_ids, skip_special_tokens=True
        )[0]

        return transcription.strip()


whisper_service = WhisperService()
