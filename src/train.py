import argparse
import json
import os

from .dataset import build_synthetic_arrays, load_manifest_arrays, make_tf_datasets
from .model import build_music_cnn


def export_tflite_model(keras_model, out_path: str):
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    with open(out_path, "wb") as f:
        f.write(tflite_bytes)
    print(f"Exported quantized TFLite model to {out_path} ({len(tflite_bytes) / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="Train the TensorFlow Music Genre & Mood CNN")
    parser.add_argument("--mode", choices=["synthetic", "manifest"], default="synthetic")
    parser.add_argument("--manifest", default="data/raw/tracks.csv")
    parser.add_argument("--samples", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-dir", default="artifacts/music_v1")
    parser.add_argument("--export-tflite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.mode == "synthetic":
        xs, y_genre, y_mood, _ = build_synthetic_arrays(num_samples=args.samples, seed=args.seed)
    else:
        xs, y_genre, y_mood, _ = load_manifest_arrays(args.manifest)

    train_ds, val_ds = make_tf_datasets(xs, y_genre, y_mood, batch_size=args.batch_size, seed=args.seed)
    model = build_music_cnn(input_shape=xs.shape[1:])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss={
            "genre_output": "sparse_categorical_crossentropy",
            "mood_output": "sparse_categorical_crossentropy",
        },
        loss_weights={"genre_output": 1.0, "mood_output": 0.8},
        metrics={"genre_output": ["accuracy"], "mood_output": ["accuracy"]},
    )

    best_path = os.path.join(args.out_dir, "best_model.keras")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(best_path, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(args.out_dir, "logs")),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    metrics_path = os.path.join(args.out_dir, "history.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)
    print(f"Saved model to {best_path} and training history to {metrics_path}")

    if args.export_tflite:
        export_tflite_model(model, os.path.join(args.out_dir, "model_quant.tflite"))


if __name__ == "__main__":
    main()
