# Rec-Tune: Content-Based Multimedia Audio Database & Genre Retrieval

**Rec-Tune** is a Multimedia Database (MMDB) retrieval engine that indexes real 30-second audio waveforms, extracts dual feature representations, supports content-based similarity queries via uploaded audio files or streaming links (Spotify, YouTube, Apple Music, Deezer), predicts **Main Genres & Sub-Genres** via distance-weighted $k$-NN voting, and provides an interactive **2×2 Representation & Similarity Measure Comparison** view.

---

## Architecture & Low-Cost AWS Design

- **Offline Bulk Indexer (`pipeline/ingest.py`, Python)**:
  - Stratifies tracks across all **17 main genres** and **1,276 mapped sub-genres** from the Kaggle Top 10k Spotify dataset (`annas-archive-top-10k-spotify-songs-metadata-2025`), filtering out non-music white-noise/ambient sleep loops.
  - Acquires exact 30-second audio previews via **Deezer ISRC Lookup** (with Deezer/iTunes search fallback) and stores raw audio objects locally (`data/audio/`) and/or in **AWS S3** (`s3://<bucket>/audio/<track_id>.<ext>`).
  - Extracts two vector representations per multimedia object and stores packed little-endian `float32` blobs + extensible emotion/lyrics metadata in **SQLite (`data/rectune.db`)**:
    1. **68-D Handcrafted Librosa DSP Vector** (Z-score standardized across the dataset): 20 MFCC means & stds (`40`), 12 Chroma pitch classes (`12`), 7 Spectral Contrast bands (`7`), Spectral Centroid/Bandwidth/Rolloff/ZCR means & stds (`8`), and Tempo BPM (`1`).
    2. **1024-D YAMNet Deep Audio Embedding** ($L_2$-normalized): Penultimate 1024-D embedding layer mean-pooled from Google's AudioSet MobileNetV1 CNN running purely on CPU via `onnxruntime` (~15 MB model, no PyTorch/TensorFlow required).
- **Go Backend & In-Memory Vector Engine (`backend/`, Go)**:
  - Pure-Go (`CGO_ENABLED=0` via `modernc.org/sqlite`) HTTP server that loads all `float32` vectors into contiguous RAM (~43 MB for 9,887 tracks), mean-centers `YAMNet` vectors to eliminate non-negative ReLU cone hubness, executes **Cosine Similarity** and **Euclidean ($L_2$) Distance** scans in **< 4 ms**, aggregates **Bayes prior-calibrated** main-genre/sub-genre confidences, computes pairwise **Overlap@K** and **Jaccard@K**, resolves Spotify/YouTube/Apple Music/Deezer URLs, and generates **AWS S3 Presigned Audio URLs** so browsers stream audio directly from S3.
  - **Fagin's Top-$K$ Middleware Aggregation Engine (`backend/internal/search/aggregation.go`)**: Decomposes each audio object into **$m = 4$ independent sorted streams**—**Semantic Audio (`1024-D` YAMNet)**, **Timbre (`40-D` MFCCs)**, **Harmony (`19-D` Chroma + Spectral Contrast)**, and **Rhythm & Dynamics (`9-D` Spectral Descriptors + Tempo)**—and implements **Threshold Algorithm (`TA`)**, **Fagin's Algorithm (`FA`)**, **No-Random-Access (`NRA`)** with exact $[W(d), B(d)]$ bound certification (`0` random accesses), and **Naive Linear Scan** with full sorted/random access telemetry.
- **Warm Audio Extractor Sidecar (`pipeline/sidecar.py`, FastAPI)**:
  - Single-worker local service (`127.0.0.1:8001/extract`) keeping `onnxruntime` + `librosa` warm in ~200 MB RAM so user audio uploads and resolved links use the exact same feature pipeline as offline indexing.
- **React + TypeScript Frontend (`frontend/`)**:
  - Supports Song Links / Text Search, Drag-and-Drop Audio File Uploads, Dataset Genre Browsing, inline 30-second audio preview playback, and a **2×2 Feature & Similarity Comparison Matrix**.

---

## Quick Start (Local Development)

### 1. Index Audio Dataset (Resumable)
```powershell
# Ingest a 220-track genre-stratified pilot locally (or scale to --limit 3000)
uv run python -m pipeline.ingest --limit 220
```

### 2. Start the Warm Python Feature Sidecar (`:8001`)
```powershell
uv run python -m pipeline.sidecar
```

### 3. Build Frontend & Start the Go Server (`:8090`)
```powershell
cd frontend
npm install
npm run build
cd ../backend
go run ./cmd/server
```
Then open **http://localhost:8090** (or run `.\start-local.ps1` from the project root to start both services together).

---

## Deploying to AWS EC2 + S3 (Near-\$0 / Free-Tier Friendly)

1. **Create an S3 Bucket** (e.g., `rec-tune-audio-mmdb`) and configure CORS for `GET`/`HEAD` so browsers can stream presigned audio previews:
   ```json
   [
     {
       "AllowedHeaders": ["*"],
       "AllowedMethods": ["GET", "HEAD"],
       "AllowedOrigins": ["*"],
       "MaxAgeSeconds": 3600
     }
   ]
   ```
2. **Upload Your Indexed Audio & SQLite Snapshot to S3** from your local machine:
   ```powershell
   # Either sync already-indexed local tracks & DB to S3:
   uv run python -m pipeline.ingest --sync-s3-only --s3-bucket rec-tune-audio-mmdb --aws-region us-east-1

   # Or scale up to 3,000 songs while uploading directly to S3 (~1.2 GB = ~$0.03/mo on S3):
   uv run python -m pipeline.ingest --limit 3000 --upload-s3 --s3-bucket rec-tune-audio-mmdb --aws-region us-east-1
   ```
3. **Launch a Free-Tier EC2 Instance** (`t3.micro` or `t4g.small`, Ubuntu 24.04 or Amazon Linux 2023, 8–16 GB gp3 EBS):
   - Attach an **IAM Role** to the EC2 instance granting `s3:GetObject` and `s3:ListBucket` on `arn:aws:s3:::rec-tune-audio-mmdb` and `arn:aws:s3:::rec-tune-audio-mmdb/*`.
   - Open **Inbound Port 80** (HTTP) in the EC2 Security Group.
   - Clone this repository onto the EC2 instance and run:
     ```bash
     bash deploy/ec2-setup.sh
     cp .env.example .env
     # Set S3_BUCKET=rec-tune-audio-mmdb and AWS_REGION=us-east-1 in .env
     sudo docker compose up -d --build
     ```
   - On startup, the Go container automatically downloads `db/rectune.db` from S3 into `./data/rectune.db` and serves presigned S3 audio URLs for every search result.

---

## Stretch Goal Extensibility (Emotion & Lyrics Search)

The SQLite `tracks` schema ([pipeline/db.py](pipeline/db.py)) already stores:
- Extracted acoustic attributes (`extracted_tempo`, `extracted_pitch_hz`, `spectral_centroid`)
- Musical emotion coordinates (`valence`, `energy`, `danceability`, `acousticness`, `instrumentalness`, `musical_key`, `musical_mode`)
- Pre-classified Russell's Circumplex `emotion_quadrant` (*Happy / Energetic*, *Angry / Intense*, *Sad / Melancholic*, *Calm / Chill*)
- Raw song `lyrics` and an extensible `lyrics_emotion_json` column ready for NLP sentiment/emotion embeddings.
