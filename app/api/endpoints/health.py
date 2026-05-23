"""Health check endpoint."""
import torch
from fastapi import APIRouter

from app.core.models import model_manager

router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "models_loaded": model_manager.is_loaded(),
        "device": str(model_manager.device) if model_manager.is_loaded() else "not_loaded",
        "cuda_available": torch.cuda.is_available(),
    }
