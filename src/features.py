import math
from typing import Tuple

import numpy as np

from .config import DURATION_SEC, GENRE_TO_ID, MOOD_TO_ID, N_MELS, SAMPLE_RATE, TARGET_FRAMES


def pad_or_crop(spec: np.ndarray, target_frames: int = TARGET_FRAMES) -> np.ndarray:
    """Pads or center-crops a 2D (n_mels, frames) spectrogram to target_frames."""
    frames = spec.shape[1]
    if frames == target_frames:
        return spec
    if frames > target_frames:
        start = (frames - target_frames) // 2
        return spec[:, start : start + target_frames]
    pad_total = target_frames - frames
    left = pad_total // 2
    right = pad_total - left
    return np.pad(spec, ((0, 0), (left, right)), mode="constant", constant_values=0.0)


def normalize_spectrogram(spec: np.ndarray) -> np.ndarray:
    mean = float(spec.mean())
    std = float(spec.std()) + 1e-6
    return ((spec - mean) / std).astype(np.float32)


def extract_log_mel_spectrogram(
    audio_path: str,
    sample_rate: int = SAMPLE_RATE,
    duration_sec: float = DURATION_SEC,
    n_mels: int = N_MELS,
    target_frames: int = TARGET_FRAMES,
) -> np.ndarray:
    """Extracts a normalized (n_mels, target_frames, 1) log-mel spectrogram via librosa."""
    import librosa

    waveform, sr = librosa.load(audio_path, sr=sample_rate, mono=True, duration=duration_sec)
    mel = librosa.feature.melspectrogram(y=waveform, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    fixed = pad_or_crop(log_mel, target_frames=target_frames)
    norm = normalize_spectrogram(fixed)
    return norm[..., np.newaxis]


# Synthetic spectral signatures for runnable end-to-end demos without large audio downloads.
_GENRE_PROFILES = {
    "ambient":    (0.20, 0.08, 0.15, 0.05),
    "classical":  (0.38, 0.16, 0.25, 0.12),
    "electronic": (0.45, 0.55, 0.85, 0.35),
    "hiphop":     (0.85, 0.32, 0.52, 0.28),
    "jazz":       (0.42, 0.28, 0.45, 0.42),
    "metal":      (0.75, 0.82, 0.92, 0.65),
    "pop":        (0.55, 0.58, 0.72, 0.22),
    "rock":       (0.62, 0.68, 0.78, 0.48),
}

_MOOD_PROFILES = {
    "calm":        (0.15, 0.18, 0.12),
    "energetic":   (0.88, 0.82, 0.45),
    "happy":       (0.62, 0.78, 0.20),
    "melancholic": (0.28, 0.32, 0.65),
    "dark":        (0.55, 0.25, 0.85),
    "focused":     (0.40, 0.48, 0.15),
}


def generate_synthetic_spectrogram(
    genre: str,
    mood: str,
    rng: np.random.Generator,
    n_mels: int = N_MELS,
    target_frames: int = TARGET_FRAMES,
) -> np.ndarray:
    """
    Produces a structured synthetic log-mel spectrogram reflecting genre bass/mid/beat
    and mood energy/brightness/tension patterns.
    """
    if genre not in GENRE_TO_ID:
        raise ValueError(f"Unknown genre: {genre}")
    if mood not in MOOD_TO_ID:
        raise ValueError(f"Unknown mood: {mood}")

    bass, mid, beat_rate, harmonic = _GENRE_PROFILES[genre]
    energy, brightness, tension = _MOOD_PROFILES[mood]

    freqs = np.linspace(0.0, 1.0, n_mels, dtype=np.float32)[:, np.newaxis]
    times = np.linspace(0.0, 1.0, target_frames, dtype=np.float32)[np.newaxis, :]

    freq_env = (
        bass * np.exp(-((freqs - 0.12) ** 2) / 0.025)
        + mid * np.exp(-((freqs - 0.50) ** 2) / 0.06)
        + brightness * 0.6 * np.exp(-((freqs - 0.82) ** 2) / 0.04)
    )
    tempo_hz = 2.0 + 10.0 * (0.6 * beat_rate + 0.4 * energy)
    pulse = 0.5 + 0.5 * np.sin(2.0 * math.pi * tempo_hz * times + rng.uniform(0, 2 * math.pi))
    harmonic_ripple = harmonic * np.cos(2.0 * math.pi * (4.0 + 6.0 * tension) * freqs) * 0.35

    spec = freq_env * (0.65 + 0.35 * pulse) + harmonic_ripple
    noise_scale = 0.12 + 0.08 * tension
    spec = spec + rng.normal(0.0, noise_scale, size=(n_mels, target_frames)).astype(np.float32)

    norm = normalize_spectrogram(spec)
    return norm[..., np.newaxis]


def build_synthetic_arrays(
    num_samples: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Generates balanced synthetic spectrograms, integer genre/mood labels, and track metadata."""
    from .config import DEFAULT_GENRE_MOODS, GENRES

    rng = np.random.default_rng(seed)
    xs = np.zeros((num_samples, N_MELS, TARGET_FRAMES, 1), dtype=np.float32)
    y_genre = np.zeros((num_samples,), dtype=np.int32)
    y_mood = np.zeros((num_samples,), dtype=np.int32)
    metadata = []

    for i in range(num_samples):
        genre = GENRES[i % len(GENRES)]
        allowed_moods = DEFAULT_GENRE_MOODS[genre]
        mood = str(rng.choice(allowed_moods))
        xs[i] = generate_synthetic_spectrogram(genre, mood, rng)
        y_genre[i] = GENRE_TO_ID[genre]
        y_mood[i] = MOOD_TO_ID[mood]
        metadata.append({
            "track_id": f"track_{i:04d}",
            "title": f"{genre.capitalize()} {mood.capitalize()} #{i:04d}",
            "artist": f"Demo Artist {i % 25}",
            "genre": genre,
            "mood": mood,
        })

    return xs, y_genre, y_mood, metadata
