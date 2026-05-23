"""NLLB translation service."""
import torch

from app.config import settings
from app.core.models import model_manager


LANGUAGE_CODES = {
    "hausa":   "hau_Latn",
    "yoruba":  "yor_Latn",
    "igbo":    "ibo_Latn",
    "english": "eng_Latn",
}


class NLLBService:
    def translate(self, text: str, source_language: str, target_language: str) -> str:
        if not model_manager.is_loaded():
            raise RuntimeError("Models are not loaded")

        if source_language == target_language:
            return text

        src_code = LANGUAGE_CODES.get(source_language)
        tgt_code = LANGUAGE_CODES.get(target_language)
        if src_code is None:
            raise ValueError(f"Unsupported source language: {source_language}")
        if tgt_code is None:
            raise ValueError(f"Unsupported target language: {target_language}")

        model_manager.nllb_tokenizer.src_lang = src_code
        inputs = model_manager.nllb_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(model_manager.device)

        target_id = model_manager.nllb_tokenizer.convert_tokens_to_ids(tgt_code)

        with torch.no_grad():
            outputs = model_manager.nllb_model.generate(
                **inputs,
                forced_bos_token_id=target_id,
                max_length=512,
                num_beams=settings.NUM_BEAMS,
            )

        translation = model_manager.nllb_tokenizer.batch_decode(
            outputs, skip_special_tokens=True
        )[0]

        return translation.strip()


nllb_service = NLLBService()
