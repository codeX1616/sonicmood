import os
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .config import GENRES, MOODS
from .recommender import TrackRecommender


app = FastAPI(title="Smart Music Genre & Mood Recommender")
_index_dir = os.environ.get("MUSIC_INDEX_DIR", "artifacts/index_v1")
_recommender: Optional[TrackRecommender] = None


def _get_recommender() -> TrackRecommender:
    global _recommender
    if _recommender is None:
        if not os.path.exists(os.path.join(_index_dir, "embeddings.npz")):
            raise HTTPException(
                status_code=503,
                detail=f"Recommendation index not found at '{_index_dir}'. Run src.build_index first.",
            )
        _recommender = TrackRecommender.load(_index_dir)
    return _recommender


class TrackRecommendRequest(BaseModel):
    track_id: str
    top_k: int = 5
    genre: Optional[str] = None
    mood: Optional[str] = None


@app.get("/health")
def health():
    ready = os.path.exists(os.path.join(_index_dir, "embeddings.npz"))
    return {"status": "ok", "index_ready": ready, "index_dir": _index_dir}


@app.get("/labels")
def labels():
    return {"genres": GENRES, "moods": MOODS}


@app.get("/tracks")
def list_tracks(limit: int = 50):
    rec = _get_recommender()
    return {"tracks": rec.metadata[:limit], "total": len(rec.metadata)}


@app.post("/recommend/by-track")
def recommend_by_track(req: TrackRecommendRequest):
    rec = _get_recommender()
    try:
        items = rec.recommend_by_track(
            req.track_id,
            top_k=req.top_k,
            genre_filter=req.genre,
            mood_filter=req.mood,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Track '{req.track_id}' not found")
    return {"query_track": req.track_id, "recommendations": items}
