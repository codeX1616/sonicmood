from .config import EMBEDDING_DIM, GENRES, MOODS, N_MELS, TARGET_FRAMES


def build_music_cnn(
    input_shape=(N_MELS, TARGET_FRAMES, 1),
    embedding_dim: int = EMBEDDING_DIM,
    num_genres: int = len(GENRES),
    num_moods: int = len(MOODS),
    dropout: float = 0.3,
):
    """
    Keras Functional API multi-head CNN that jointly learns:
      - genre classification
      - mood classification
      - an L2-normalized embedding space for similarity recommendation
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=input_shape, name="log_mel_input")
    x = inputs

    for block_idx, filters in enumerate((32, 64, 128)):
        x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, name=f"conv{block_idx + 1}a")(x)
        x = layers.BatchNormalization(name=f"bn{block_idx + 1}a")(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False, name=f"conv{block_idx + 1}b")(x)
        x = layers.BatchNormalization(name=f"bn{block_idx + 1}b")(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool{block_idx + 1}")(x)
        x = layers.Dropout(dropout * 0.6)(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dense(embedding_dim, activation="relu", name="track_embedding_raw")(x)
    x = layers.Dropout(dropout)(x)
    embedding = layers.Lambda(
        lambda t: tf.math.l2_normalize(t, axis=-1),
        name="track_embedding",
    )(x)

    genre_output = layers.Dense(num_genres, activation="softmax", name="genre_output")(embedding)
    mood_output = layers.Dense(num_moods, activation="softmax", name="mood_output")(embedding)

    model = models.Model(inputs=inputs, outputs={"genre_output": genre_output, "mood_output": mood_output}, name="music_genre_mood_cnn")
    return model


def build_embedding_model(trained_model):
    """Extracts the L2-normalized penultimate track embedding model."""
    from tensorflow.keras import models

    return models.Model(
        inputs=trained_model.input,
        outputs=trained_model.get_layer("track_embedding").output,
        name="track_embedding_extractor",
    )
