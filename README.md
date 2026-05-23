# Naija ASR & Translation API

A FastAPI backend that powers speech recognition and translation for three Nigerian languages — **Hausa, Yoruba, and Igbo** — plus English. It transcribes voice to text with fine-tuned Whisper models and translates between languages with Meta's NLLB-200. Deployed on Hugging Face Spaces with a permanent public endpoint.

> **Mobile app:** This backend serves the [Naija Translator mobile app](https://github.com/codeLumi/naija-asr-app). See that repo for the React Native client.

## Features

### Speech Recognition (ASR)

- **Nigerian language transcription** — Hausa, Yoruba, and Igbo via a fine-tuned Whisper model (`codeLumi/whisper-naija-v3b`, ~10% WER)
- **English transcription** — high-accuracy English voice via `openai/whisper-base`
- **Automatic model routing** — the API picks the right model based on the requested language
- **Multi-format audio** — accepts m4a, mp3, wav, and webm (decoded via ffmpeg)

### Translation

- **Bidirectional translation** — between English and any of the three Nigerian languages
- **Nigerian-to-Nigerian** — e.g. Hausa to Yoruba
- Powered by **NLLB-200** with FLORES language codes

### Pipeline

- **One-shot voice translation** — audio in, translated text out (ASR + translation chained)

## Tech Stack

| Layer            | Technology                                   |
| ---------------- | -------------------------------------------- |
| API framework    | FastAPI                                      |
| ASR models       | Whisper (fine-tuned + base) via Transformers |
| Translation      | NLLB-200 (distilled 1.3B)                    |
| Audio processing | librosa, soundfile, ffmpeg                   |
| ML runtime       | PyTorch                                      |
| Server           | Uvicorn                                      |
| Container        | Docker                                       |
| Hosting          | Hugging Face Spaces                          |

## Models

All models are hosted on Hugging Face:

| Model                              | Purpose                   | Link                                                              |
| ---------------------------------- | ------------------------- | ----------------------------------------------------------------- |
| `codeLumi/whisper-naija-v3b`       | Hausa / Yoruba / Igbo ASR | [HF Hub](https://huggingface.co/codeLumi/whisper-naija-v3b)       |
| `openai/whisper-base`              | English ASR               | [HF Hub](https://huggingface.co/openai/whisper-base)              |
| `facebook/nllb-200-distilled-1.3B` | Translation               | [HF Hub](https://huggingface.co/facebook/nllb-200-distilled-1.3B) |

The Nigerian ASR model was fine-tuned on balanced Hausa, Yoruba, and Igbo speech data, reaching a word error rate of approximately **9.86%**.

## Architecture

```
                         ┌─────────────────────────┐
   Audio / Text  ───────▶│      FastAPI Server      │
                         │   (Hugging Face Space)   │
                         └────────────┬─────────────┘
                                      │
              ┌───────────────────────┼───────────────────────┐
              ▼                       ▼                       ▼
     ┌──────────────┐        ┌──────────────┐        ┌──────────────┐
     │  Whisper v3b │        │ Whisper base │        │   NLLB-200   │
     │ (Naija ASR)  │        │ (English ASR)│        │ (Translation)│
     └──────────────┘        └──────────────┘        └──────────────┘

   Language routing decides which ASR model handles the request.
   The pipeline endpoint chains ASR → Translation in one call.
```

## API Endpoints

| Method | Endpoint          | Description                                 |
| ------ | ----------------- | ------------------------------------------- |
| `GET`  | `/api/health`     | Health check and model load status          |
| `POST` | `/api/transcribe` | Audio file → text (auto-routes by language) |
| `POST` | `/api/translate`  | Text → translated text                      |
| `POST` | `/api/pipeline`   | Audio file → transcription → translation    |

Interactive API docs are available at `/docs` (Swagger UI) when the server is running.

### Example: Translate

```bash
curl -X POST "https://<your-space>.hf.space/api/translate" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Good morning",
    "source_language": "english",
    "target_language": "hausa"
  }'
```

### Supported Languages

| Language | Code      |
| -------- | --------- |
| English  | `english` |
| Hausa    | `hausa`   |
| Yoruba   | `yoruba`  |
| Igbo     | `igbo`    |

## Project Structure

```
app/
├── main.py                # FastAPI app + startup model loading
├── config.py              # Settings loaded from environment
├── api/
│   └── endpoints/
│       ├── health.py      # GET  /api/health
│       ├── transcribe.py  # POST /api/transcribe
│       ├── translate.py   # POST /api/translate
│       └── pipeline.py    # POST /api/pipeline
├── core/
│   ├── models.py          # ModelManager — loads & holds all models
│   └── audio_utils.py     # Audio decoding & resampling
├── schemas/               # Pydantic request/response models
└── services/
    ├── whisper_service.py # Transcription with language routing
    └── nllb_service.py    # Translation with FLORES codes
```

## Getting Started

### Prerequisites

- Python 3.11+
- ffmpeg (for audio decoding)
- A Hugging Face account & access token (for downloading models)

### Local Development

```bash
# Clone the repo
git clone https://github.com/codeLumi/naija-asr-backend.git
cd naija-asr-backend

# Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# then edit .env and add your HF_TOKEN

# Run the server
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000` and docs at `http://localhost:8000/docs`.

> **Note:** On CPU, NLLB-1.3B translation is slow (tens of seconds). A GPU or the distilled 600M model is recommended for faster local testing.

### Environment Variables

| Variable           | Description               | Default                            |
| ------------------ | ------------------------- | ---------------------------------- |
| `HF_TOKEN`         | Hugging Face access token | _(required)_                       |
| `WHISPER_MODEL_ID` | Nigerian ASR model        | `codeLumi/whisper-naija-v3b`       |
| `NLLB_MODEL_ID`    | Translation model         | `facebook/nllb-200-distilled-1.3B` |
| `DEVICE`           | `auto`, `cpu`, or `cuda`  | `auto`                             |

## Deployment

This backend is deployed on **Hugging Face Spaces** using Docker. The `Dockerfile` installs ffmpeg, sets up the environment, and runs the server on port 7860. The `HF_TOKEN` is stored as a Space secret (never committed to the repo).

To deploy your own copy:

1. Create a new **Docker** Space on Hugging Face
2. Push this code to the Space repo
3. Add `HF_TOKEN` under **Settings → Variables and secrets**
4. The Space builds and serves automatically

## Limitations & Future Work

- **Tonal accuracy** — Nigerian languages use tone marks and diacritics that can be dropped during transcription, particularly in noisy conditions. This was most noticeable in Yoruba testing; systematic evaluation across languages and audio conditions is future work.
- **CPU inference is slow.** Switching the translation model to `facebook/nllb-200-distilled-600M` or running on GPU significantly improves latency.
- **English → Nigerian translation** quality is weaker than the reverse direction and could benefit from fine-tuning.

## Documentation

Detailed documentation lives in the `docs/` folder:

- **[DOCUMENTATION.md](docs/DOCUMENTATION.md)** — system design, model details, and API reference

## Acknowledgements

- [OpenAI Whisper](https://github.com/openai/whisper) for the base ASR architecture
- [Meta NLLB](https://ai.meta.com/research/no-language-left-behind/) for translation
- [Hugging Face](https://huggingface.co) for model hosting and Spaces
