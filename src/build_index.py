import argparse
import json
import os

import numpy as np

from .dataset import build_synthetic_arrays, load_manifest_arrays
from .model import build_embedding_model


def main():
    parser = argparse.ArgumentParser(description="Extract track embeddings and build similarity index")
    parser.add_argument("--model", required=True, help="Path to trained .keras model")
    parser.add_argument("--mode", choices=["synthetic", "manifest"], default="synthetic")
    parser.add_argument("--manifest", default="data/raw/tracks.csv")
    parser.add_argument("--num-tracks", type=int, default=200)
    parser.add_argument("--out-dir", default="artifacts/index_v1")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    import tensorflow as tf

    os.makedirs(args.out_dir, exist_ok=True)
    if args.mode == "synthetic":
        xs, _, _, metadata = build_synthetic_arrays(num_samples=args.num_tracks, seed=args.seed)
    else:
        xs, _, _, metadata = load_manifest_arrays(args.manifest)

    trained = tf.keras.models.load_model(args.model, safe_mode=False)
    extractor = build_embedding_model(trained)
    embeddings = extractor.predict(xs, batch_size=32, verbose=0).astype(np.float32)

    np.savez_compressed(os.path.join(args.out_dir, "embeddings.npz"), embeddings=embeddings)
    with open(os.path.join(args.out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Indexed {len(metadata)} tracks (dim={embeddings.shape[1]}) in {args.out_dir}")


if __name__ == "__main__":
    main()
