"""Audio utilities — load any audio format and prepare it for Whisper."""
import io
from typing import Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample

TARGET_SR = 16_000


def load_audio_bytes(audio_bytes: bytes) -> Tuple[np.ndarray, int]:
    """Decode audio bytes into a 1-D float32 numpy array."""
    try:
        with io.BytesIO(audio_bytes) as buf:
            audio_array, sr = sf.read(buf, dtype="float32", always_2d=False)
        return audio_array, sr
    except Exception:
        import librosa
        with io.BytesIO(audio_bytes) as buf:
            audio_array, sr = librosa.load(buf, sr=None, mono=False)
        return audio_array.astype(np.float32), sr


def prepare_audio(audio_bytes: bytes) -> np.ndarray:
    """Full preprocessing pipeline: bytes -> 16kHz mono float32."""
    audio, sr = load_audio_bytes(audio_bytes)

    if audio.ndim > 1:
        audio = audio.mean(axis=-1 if audio.shape[0] > audio.shape[1] else 0)

    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
        if np.abs(audio).max() > 1.0:
            audio = audio / 32768.0

    if sr != TARGET_SR:
        target_len = int(len(audio) * TARGET_SR / sr)
        audio = resample(audio, target_len).astype(np.float32)

    audio = audio.reshape(-1)
    return audio
