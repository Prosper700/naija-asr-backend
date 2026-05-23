# Technical Documentation — Naija ASR & Translation API

This document covers the system design, the model development journey, the API reference, and deployment details for the Naija ASR & Translation backend.

---

## Table of Contents

1. [Problem & Goal](#problem--goal)
2. [System Overview](#system-overview)
3. [The ASR Model Journey](#the-asr-model-journey)
4. [Translation](#translation)
5. [Audio Processing Pipeline](#audio-processing-pipeline)
6. [API Reference](#api-reference)
7. [Deployment](#deployment)
8. [Limitations & Future Work](#limitations--future-work)

---

## Problem & Goal

Most speech and translation tools support major world languages but offer little for Nigerian languages. The goal of this project is a working voice-and-text translation system for **Hausa, Yoruba, and Igbo**, with English as a bridge language, accessible through a mobile app backed by a hosted API.

The backend has three responsibilities:

1. Transcribe speech in a Nigerian language (or English) into text.
2. Translate text between English and the Nigerian languages.
3. Chain the two so a user can speak and receive a translation in one step.

---

## System Overview

The backend is a FastAPI application that loads three machine learning models at startup and exposes them through a small set of endpoints. It runs in a Docker container on Hugging Face Spaces.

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
```

A `ModelManager` singleton loads and holds all three models in memory. Requests are routed to the correct model based on the language specified in the request.

---

## The ASR Model Journey

The Nigerian ASR model (`whisper-naija-v3b`) was the result of several training iterations. The journey is worth documenting because it shaped the final design decisions.

### Iterations

| Version | Data                                    | Steps     | Result        | Notes                            |
| ------- | --------------------------------------- | --------- | ------------- | -------------------------------- |
| v2      | Hausa + Yoruba only (~1,200 clips)      | 500       | WER ~22%      | First working baseline           |
| v3      | Added Igbo, unbalanced (~2,350 clips)   | 500       | WER ~55%      | Unbalanced data hurt performance |
| **v3b** | **Balanced 450/lang × 3 (1,350 clips)** | **1,000** | **WER 9.86%** | **Production model**             |
| v4      | ~90,000 streamed clips                  | 3,000     | WER 94–98%    | Failed — see below               |

### v3b Training Metrics

The fine-tuning run that produced v3b, evaluated every 200 steps:

| Step | Train Loss | Validation Loss | WER (%)  |
| ---- | ---------- | --------------- | -------- |
| 200  | 0.1735     | 0.1498          | **9.86** |
| 400  | 0.0650     | 0.1557          | 12.66    |
| 600  | 0.0325     | 0.1920          | 13.67    |
| 800  | 0.0012     | 0.1623          | 11.29    |
| 1000 | 0.0007     | 0.1634          | 11.58    |

### Key Observation: Overfitting

The best word error rate (9.86%) occurred early, at step 200. After that:

- **Training loss kept falling** (0.17 → 0.0007), meaning the model fit the training set ever more tightly.
- **WER and validation loss rose**, meaning generalization to unseen speech got worse.

This is textbook overfitting — the model memorized the training clips rather than learning generalizable speech patterns. Using best-checkpoint selection (by WER) ensures the deployed model is the strongest one rather than simply the last.

### Why v4 Failed

v4 was an attempt to improve v3b by training on far more data (~90,000 streamed clips, 3,000 steps). It performed dramatically worse (WER 94–98%). The likely causes:

- **Too few epochs per clip.** With so much data and limited steps, each clip was seen roughly once, versus v3b's ~17 passes over a small, clean, balanced set.
- **Streaming data quality varied**, introducing noise the model couldn't average out in a single pass.
- **Lost diacritics and tonal marks**, which matter heavily for Yoruba and Igbo.

The lesson: for this task, a **small, clean, balanced dataset trained for enough epochs** beat a large, noisy one trained briefly. v3b remained the production model.

### Final Hyperparameters (v3b)

| Parameter       | Value                             |
| --------------- | --------------------------------- |
| Base model      | `openai/whisper-small`            |
| Learning rate   | 5e-5                              |
| Batch size      | 4 (grad. accumulation 4)          |
| Training steps  | 1,000 (~17 epochs)                |
| Data            | 450 clips × 3 languages, balanced |
| Best checkpoint | Step 200 (WER 9.86%)              |

---

## Translation

Translation uses Meta's **NLLB-200** (distilled 1.3B). Each language maps to a FLORES-200 code:

| Language | FLORES code |
| -------- | ----------- |
| English  | `eng_Latn`  |
| Hausa    | `hau_Latn`  |
| Yoruba   | `yor_Latn`  |
| Igbo     | `ibo_Latn`  |

The translation service sets the source language on the tokenizer and forces the target language's BOS token during generation, so the model produces text in the requested language.

Translation quality is strongest from Nigerian languages **into** English. The reverse direction (English into a Nigerian language) is weaker and is a candidate for future fine-tuning.

---

## Audio Processing Pipeline

Uploaded audio can arrive in several formats (m4a from phones, mp3, wav, webm). Before reaching Whisper it is normalised:

```
Uploaded audio bytes
        │
        ▼
Write to temp file
        │
        ▼
librosa.load  ──▶  decode (via ffmpeg) + resample to 16 kHz + convert to mono
        │
        ▼
float32 NumPy array  ──▶  Whisper feature extractor
```

Whisper expects 16 kHz mono audio, so resampling is mandatory. Using librosa with an ffmpeg backend lets the pipeline accept compressed container formats like m4a that raw audio libraries cannot read directly.

---

## API Reference

Base path: `/api`

### `GET /health`

Returns service status and whether models are loaded.

**Response**

```json
{
  "status": "ok",
  "models_loaded": true,
  "device": "cpu"
}
```

### `POST /transcribe`

Transcribe an audio file to text. The language determines which ASR model is used.

**Request** (multipart/form-data)

| Field      | Type   | Description                             |
| ---------- | ------ | --------------------------------------- |
| `audio`    | file   | Audio file (m4a, mp3, wav, webm)        |
| `language` | string | `english`, `hausa`, `yoruba`, or `igbo` |

**Response**

```json
{
  "transcription": "na san shugaban dalibai maza na makarantar",
  "language": "hausa"
}
```

### `POST /translate`

Translate text from one language to another.

**Request** (application/json)

```json
{
  "text": "Good morning",
  "source_language": "english",
  "target_language": "hausa"
}
```

**Response**

```json
{
  "translation": "Barka da safe",
  "source_language": "english",
  "target_language": "hausa"
}
```

### `POST /pipeline`

Transcribe audio, then translate the result — in a single call.

**Request** (multipart/form-data)

| Field             | Type   | Description                  |
| ----------------- | ------ | ---------------------------- |
| `audio`           | file   | Audio file                   |
| `source_language` | string | Language spoken in the audio |
| `target_language` | string | Language to translate into   |

**Response**

```json
{
  "transcription": "na san shugaban dalibai",
  "translation": "I know the leader of the students",
  "source_language": "hausa",
  "target_language": "english"
}
```

---

## Deployment

The backend runs on **Hugging Face Spaces** as a Docker container.

- The `Dockerfile` is based on `python:3.11-slim`, installs `ffmpeg` and `libsndfile1`, runs as a non-root user, and starts Uvicorn on port 7860 (the port Spaces expects).
- Models download from the Hugging Face Hub on first build and are cached.
- The `HF_TOKEN` is provided as a **Space secret**, never committed to the repository.

On the free CPU tier, model inference is slow (translation can take tens of seconds with the 1.3B model). For production-grade latency, options include using a GPU Space, or switching to `nllb-200-distilled-600M`.

---

## Limitations & Future Work

| Area               | Current state                                                  | Possible improvement                                         |
| ------------------ | -------------------------------------------------------------- | ------------------------------------------------------------ |
| Tonal accuracy     | Tone marks can drop, esp. in noisy audio (seen most in Yoruba) | Systematic eval across languages + noise; more balanced data |
| Inference speed    | Slow on free CPU tier                                          | GPU hosting or 600M translation model                        |
| English → Nigerian | Weaker than reverse direction                                  | Fine-tune NLLB on this direction                             |
| Languages          | 3 Nigerian + English                                           | Add more Nigerian languages (e.g. Pidgin)                    |

A note on tonal accuracy: Nigerian languages rely on tone marks and diacritics that can be dropped during transcription, particularly in noisy recording conditions. This was most noticeable in Yoruba testing so far, but it has not yet been systematically measured across all three languages or across quiet versus noisy audio — that evaluation is planned future work.

The model development journey — particularly the v3b vs v4 comparison — demonstrates a central finding: for low-resource speech tasks, **data quality and balance, combined with adequate epochs, mattered more than raw data volume.**
