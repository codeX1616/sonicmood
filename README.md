# sonicmood — Smart Music Genre & Mood Recommender (TensorFlow / Keras)

A multi-task audio intelligence system built with **TensorFlow / Keras** that classifies tracks by **genre** and **mood**, learns L2-normalized **track embeddings**, and serves cosine-similarity recommendations via CLI or FastAPI.

Includes a **synthetic spectrogram mode** so you can train, build an index, and query recommendations immediately before plugging in a real dataset (e.g., GTZAN or FMA).

## Architecture

```text
Audio (.wav/.mp3) or Synthetic Log-Mel Spectrogram (64 × 128 × 1)
        │
        ▼
  Keras Multi-Head CNN (Conv2D + BatchNorm + MaxPool + GlobalAvgPool)
        │
        ▼
  Dense(128) → L2-Normalized Track Embedding
   ├── Genre Head → softmax (8 genres)
   ├── Mood Head  → softmax (6 moods)
   └── Embedding Index → Cosine Similarity Recommender (FastAPI / CLI)
```

## Project Structure

```text
sonicmood/
├── src/
│   ├── config.py        # Audio specs, genre/mood labels, default paths
│   ├── features.py      # librosa log-mel extraction + synthetic generator
│   ├── dataset.py       # tf.data pipelines with SpecAugment-style masking
│   ├── model.py         # Keras Functional API multi-head CNN + embedding model
│   ├── train.py         # Training loop, callbacks, TensorBoard, TFLite export
│   ├── build_index.py   # Batch embedding extraction to .npz + metadata JSON
│   ├── recommender.py   # Cosine-similarity recommender + filters + CLI
│   └── api.py           # FastAPI endpoints (/tracks, /recommend/*, /labels)
└── tests/
    └── test_recommender.py  # Pure-Python unit tests (no TF required to run)
```

## Setup

Use Python **3.10–3.12** for TensorFlow wheel compatibility:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart (Synthetic Demo Mode)

### 1. Train the multi-head CNN (and optionally export TFLite)
```bash
python -m src.train --mode synthetic --samples 800 --epochs 15 --out-dir artifacts/music_v1 --export-tflite
```

### 2. Build the track embedding index
```bash
python -m src.build_index \
  --model artifacts/music_v1/best_model.keras \
  --mode synthetic \
  --num-tracks 200 \
  --out-dir artifacts/index_v1
```

### 3. Query similar tracks from CLI
```bash
python -m src.recommender \
  --index-dir artifacts/index_v1 \
  --track-id track_0001 \
  --top-k 5
```

### 4. Serve as a local API
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8020
curl -X POST http://127.0.0.1:8020/recommend/by-track \
  -H "Content-Type: application/json" \
  -d '{"track_id": "track_0001", "top_k": 5}'
```

## Using a Real Audio Dataset (GTZAN / FMA)

Place audio files under `data/raw/<genre>/*.wav` (and optionally provide a CSV manifest with columns `path,track_id,title,artist,genre,mood`), then train with:

```bash
python -m src.train --mode manifest --manifest data/raw/tracks.csv --epochs 30 --out-dir artifacts/music_real
```

## Monitoring with TensorBoard

```bash
tensorboard --logdir artifacts/music_v1/logs
```

## Running Unit Tests

```bash
python3 -m unittest discover -s tests -v
```
