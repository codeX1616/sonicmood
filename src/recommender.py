import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-8)


class TrackRecommender:
    """Pure-NumPy cosine-similarity recommender over L2-normalized CNN embeddings."""

    def __init__(self, embeddings: np.ndarray, metadata: List[Dict[str, object]]):
        if len(embeddings) != len(metadata):
            raise ValueError("embeddings and metadata must have the same length")
        self.embeddings = _l2_normalize(embeddings.astype(np.float32))
        self.metadata = metadata
        self.id_to_idx = {str(item["track_id"]): i for i, item in enumerate(metadata)}

    @classmethod
    def load(cls, index_dir: str) -> "TrackRecommender":
        emb_path = os.path.join(index_dir, "embeddings.npz")
        meta_path = os.path.join(index_dir, "metadata.json")
        data = np.load(emb_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return cls(embeddings=data["embeddings"], metadata=metadata)

    def recommend_by_vector(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        exclude_track_id: Optional[str] = None,
        genre_filter: Optional[str] = None,
        mood_filter: Optional[str] = None,
    ) -> List[Dict[str, object]]:
        q = _l2_normalize(query_vector.reshape(1, -1).astype(np.float32))[0]
        scores = self.embeddings @ q
        ranked_indices = np.argsort(-scores)

        results = []
        for idx in ranked_indices:
            item = self.metadata[int(idx)]
            if exclude_track_id and item.get("track_id") == exclude_track_id:
                continue
            if genre_filter and item.get("genre") != genre_filter:
                continue
            if mood_filter and item.get("mood") != mood_filter:
                continue
            results.append({**item, "similarity": round(float(scores[int(idx)]), 4)})
            if len(results) >= top_k:
                break
        return results

    def recommend_by_track(
        self,
        track_id: str,
        top_k: int = 5,
        genre_filter: Optional[str] = None,
        mood_filter: Optional[str] = None,
    ) -> List[Dict[str, object]]:
        if track_id not in self.id_to_idx:
            raise KeyError(f"Unknown track_id: {track_id}")
        idx = self.id_to_idx[track_id]
        return self.recommend_by_vector(
            self.embeddings[idx],
            top_k=top_k,
            exclude_track_id=track_id,
            genre_filter=genre_filter,
            mood_filter=mood_filter,
        )


def main():
    parser = argparse.ArgumentParser(description="Find similar tracks by embedding cosine similarity")
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--track-id", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--genre", default=None)
    parser.add_argument("--mood", default=None)
    args = parser.parse_args()

    recommender = TrackRecommender.load(args.index_dir)
    recs = recommender.recommend_by_track(
        args.track_id,
        top_k=args.top_k,
        genre_filter=args.genre,
        mood_filter=args.mood,
    )
    print(json.dumps({"query_track": args.track_id, "recommendations": recs}, indent=2))


if __name__ == "__main__":
    main()
