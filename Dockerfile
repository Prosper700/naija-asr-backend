# Naija ASR Backend - Docker image
FROM python:3.11-slim

# install system deps for audio handling
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# install python deps first (better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy app code
COPY app/ ./app/
COPY .env.example ./.env

# expose port
EXPOSE 8000

# run
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
