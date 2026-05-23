"""
FastAPI application entry point for Naija ASR Backend.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.core.models import model_manager
from app.api.endpoints import transcribe, translate, pipeline, health


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting Naija ASR Backend...")
    print(f"   Whisper model:  {settings.WHISPER_MODEL_ID}")
    print(f"   NLLB model:     {settings.NLLB_MODEL_ID}")
    model_manager.load_all()
    print("Models ready!")
    yield
    print("Shutting down...")
    model_manager.unload_all()


app = FastAPI(
    title="Naija ASR Backend",
    description="Nigerian Language ASR + Translation API (Hausa, Yoruba, Igbo)",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "name": "Naija ASR Backend",
        "version": "0.1.0",
        "languages": ["Hausa", "Yoruba", "Igbo", "English"],
        "docs": "/docs",
    }


app.include_router(health.router,     prefix="/api", tags=["health"])
app.include_router(transcribe.router, prefix="/api", tags=["transcribe"])
app.include_router(translate.router,  prefix="/api", tags=["translate"])
app.include_router(pipeline.router,   prefix="/api", tags=["pipeline"])


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
