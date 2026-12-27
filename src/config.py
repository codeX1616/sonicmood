from typing import Dict, List


SAMPLE_RATE: int = 22050
DURATION_SEC: float = 10.0
N_MELS: int = 64
TARGET_FRAMES: int = 128
EMBEDDING_DIM: int = 128

GENRES: List[str] = [
    "ambient",
    "classical",
    "electronic",
    "hiphop",
    "jazz",
    "metal",
    "pop",
    "rock",
]

MOODS: List[str] = [
    "calm",
    "energetic",
    "happy",
    "melancholic",
    "dark",
    "focused",
]

GENRE_TO_ID: Dict[str, int] = {g: i for i, g in enumerate(GENRES)}
MOOD_TO_ID: Dict[str, int] = {m: i for i, m in enumerate(MOODS)}

# Priors used when generating synthetic demo tracks or weak mood labels.
DEFAULT_GENRE_MOODS: Dict[str, List[str]] = {
    "ambient": ["calm", "focused"],
    "classical": ["calm", "melancholic", "focused"],
    "electronic": ["energetic", "happy", "focused"],
    "hiphop": ["energetic", "dark", "focused"],
    "jazz": ["calm", "happy", "melancholic"],
    "metal": ["energetic", "dark"],
    "pop": ["happy", "energetic"],
    "rock": ["energetic", "dark", "melancholic"],
}
