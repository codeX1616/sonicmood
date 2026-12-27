import csv
from typing import List, Tuple

import numpy as np

from .config import GENRE_TO_ID, MOOD_TO_ID
from .features import build_synthetic_arrays, extract_log_mel_spectrogram


def load_manifest_arrays(manifest_csv: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
    """
    Loads real audio spectrograms from a CSV manifest with columns:
      path, track_id, title, artist, genre, mood
    """
    xs, y_genre, y_mood, metadata = [], [], [], []
    with open(manifest_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            spec = extract_log_mel_spectrogram(row["path"])
            xs.append(spec)
            y_genre.append(GENRE_TO_ID[row["genre"]])
            y_mood.append(MOOD_TO_ID[row["mood"]])
            metadata.append({
                "track_id": row["track_id"],
                "title": row.get("title", row["track_id"]),
                "artist": row.get("artist", "Unknown"),
                "genre": row["genre"],
                "mood": row["mood"],
                "path": row["path"],
            })
    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.array(y_genre, dtype=np.int32),
        np.array(y_mood, dtype=np.int32),
        metadata,
    )


def spec_augment(spec, labels):
    """Lightweight SpecAugment-style random time/frequency masking for tf.data."""
    import tensorflow as tf

    shape = tf.shape(spec)
    n_mels, n_frames = shape[0], shape[1]

    # Frequency mask
    f_width = tf.random.uniform([], 0, 8, dtype=tf.int32)
    f_start = tf.random.uniform([], 0, tf.maximum(1, n_mels - f_width), dtype=tf.int32)
    f_idx = tf.range(n_mels)[:, None, None]
    f_mask = tf.cast((f_idx < f_start) | (f_idx >= f_start + f_width), spec.dtype)

    # Time mask
    t_width = tf.random.uniform([], 0, 14, dtype=tf.int32)
    t_start = tf.random.uniform([], 0, tf.maximum(1, n_frames - t_width), dtype=tf.int32)
    t_idx = tf.range(n_frames)[None, :, None]
    t_mask = tf.cast((t_idx < t_start) | (t_idx >= t_start + t_width), spec.dtype)

    return spec * f_mask * t_mask, labels


def make_tf_datasets(
    xs: np.ndarray,
    y_genre: np.ndarray,
    y_mood: np.ndarray,
    val_split: float = 0.2,
    batch_size: int = 32,
    seed: int = 42,
):
    import tensorflow as tf

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(xs))
    val_size = max(1, int(len(xs) * val_split))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    train_ds = tf.data.Dataset.from_tensor_slices((
        xs[train_idx],
        {"genre_output": y_genre[train_idx], "mood_output": y_mood[train_idx]},
    ))
    train_ds = (
        train_ds.shuffle(buffer_size=len(train_idx), seed=seed)
        .map(spec_augment, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = tf.data.Dataset.from_tensor_slices((
        xs[val_idx],
        {"genre_output": y_genre[val_idx], "mood_output": y_mood[val_idx]},
    ))
    val_ds = val_ds.batch(batch_size).cache().prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds
