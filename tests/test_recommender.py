import unittest

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

from src.config import DEFAULT_GENRE_MOODS, GENRES, MOODS


@unittest.skipIf(np is None, "numpy not installed in this environment")
class TestRecommenderWithNumpy(unittest.TestCase):
    def test_synthetic_arrays_shapes(self):
        from src.config import N_MELS, TARGET_FRAMES
        from src.features import build_synthetic_arrays

        xs, y_genre, y_mood, metadata = build_synthetic_arrays(num_samples=16, seed=42)
        self.assertEqual(xs.shape, (16, N_MELS, TARGET_FRAMES, 1))
        self.assertEqual(y_genre.shape, (16,))
        self.assertEqual(y_mood.shape, (16,))
        self.assertEqual(len(metadata), 16)

    def test_cosine_recommender_and_filters(self):
        from src.recommender import TrackRecommender

        embeddings = np.array([
            [1.0, 0.0, 0.0],
            [0.95, 0.05, 0.0],
            [0.0, 1.0, 0.0],
            [0.9, 0.1, 0.0],
        ], dtype=np.float32)
        metadata = [
            {"track_id": "t1", "genre": "rock", "mood": "energetic"},
            {"track_id": "t2", "genre": "rock", "mood": "dark"},
            {"track_id": "t3", "genre": "ambient", "mood": "calm"},
            {"track_id": "t4", "genre": "metal", "mood": "dark"},
        ]
        rec = TrackRecommender(embeddings, metadata)
        top = rec.recommend_by_track("t1", top_k=2)
        self.assertEqual([r["track_id"] for r in top], ["t2", "t4"])

        filtered = rec.recommend_by_track("t1", top_k=5, mood_filter="dark")
        self.assertEqual([r["track_id"] for r in filtered], ["t2", "t4"])


class TestConfigConsistency(unittest.TestCase):
    def test_genre_mood_priors_valid(self):
        self.assertEqual(set(DEFAULT_GENRE_MOODS.keys()), set(GENRES))
        for mood_list in DEFAULT_GENRE_MOODS.values():
            for mood in mood_list:
                self.assertIn(mood, MOODS)


if __name__ == "__main__":
    unittest.main()
