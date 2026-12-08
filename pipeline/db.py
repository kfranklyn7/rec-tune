"""SQLite database schema and binary float32 serialization helpers for Rec-Tune."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "rectune.db"

DSP_DIM = 68
YAMNET_DIM = 1024

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS tracks (
    track_id TEXT PRIMARY KEY,
    rank INTEGER,
    track_name TEXT NOT NULL,
    artist_names TEXT NOT NULL,
    album_name TEXT,
    release_date TEXT,
    isrc TEXT,
    popularity INTEGER DEFAULT 0,
    duration_ms INTEGER DEFAULT 0,
    explicit INTEGER DEFAULT 0,
    main_genres TEXT NOT NULL DEFAULT '[]',
    sub_genres TEXT NOT NULL DEFAULT '[]',
    preview_source TEXT,
    preview_url TEXT,
    local_audio_path TEXT,
    s3_key TEXT,
    preview_format TEXT DEFAULT 'mp3',
    -- Extracted acoustic summary attributes
    extracted_tempo REAL,
    extracted_pitch_hz REAL,
    spectral_centroid REAL,
    -- Pre-populated & extensible columns for future Emotion & Lyrics search stretch goal
    valence REAL,
    energy REAL,
    danceability REAL,
    acousticness REAL,
    instrumentalness REAL,
    loudness REAL,
    speechiness REAL,
    musical_key INTEGER,
    musical_mode INTEGER,
    lyrics TEXT,
    emotion_quadrant TEXT,
    lyrics_emotion_json TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS track_features (
    track_id TEXT PRIMARY KEY REFERENCES tracks(track_id) ON DELETE CASCADE,
    dsp_raw BLOB NOT NULL,
    dsp_vec BLOB NOT NULL,
    yamnet_vec BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS feature_stats (
    stat_key TEXT PRIMARY KEY,
    dim INTEGER NOT NULL,
    mean_vec BLOB NOT NULL,
    std_vec BLOB NOT NULL,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_tracks_isrc ON tracks(isrc);
CREATE INDEX IF NOT EXISTS idx_tracks_popularity ON tracks(popularity DESC);
"""


def pack_f32(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype="<f4").ravel()
    return arr.tobytes()


def unpack_f32(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f4").copy()


def connect_db(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    return conn


def compute_emotion_quadrant(valence: float | None, energy: float | None) -> str | None:
    """Russell's Circumplex Model quadrant helper for future emotion stretch goal."""
    if valence is None or energy is None or np.isnan(valence) or np.isnan(energy):
        return None
    if valence >= 0.5 and energy >= 0.5:
        return "Happy / Energetic"
    if valence < 0.5 and energy >= 0.5:
        return "Angry / Intense"
    if valence < 0.5 and energy < 0.5:
        return "Sad / Melancholic"
    return "Calm / Chill"


def recompute_and_standardize_dsp(conn: sqlite3.Connection) -> tuple[np.ndarray, np.ndarray]:
    """Compute dataset-wide Z-score mean/std over dsp_raw and update dsp_vec + feature_stats."""
    rows = conn.execute("SELECT track_id, dsp_raw FROM track_features").fetchall()
    if not rows:
        mean = np.zeros(DSP_DIM, dtype=np.float32)
        std = np.ones(DSP_DIM, dtype=np.float32)
        return mean, std

    raw_matrix = np.vstack([unpack_f32(r["dsp_raw"]) for r in rows]).astype(np.float32)
    mean = raw_matrix.mean(axis=0).astype(np.float32)
    std = raw_matrix.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    standardized = (raw_matrix - mean) / std
    updates = [
        (pack_f32(standardized[idx]), rows[idx]["track_id"])
        for idx in range(len(rows))
    ]
    with conn:
        conn.executemany(
            "UPDATE track_features SET dsp_vec = ? WHERE track_id = ?",
            updates,
        )
        conn.execute(
            """
            INSERT INTO feature_stats (stat_key, dim, mean_vec, std_vec, updated_at)
            VALUES ('dsp', ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(stat_key) DO UPDATE SET
                dim = excluded.dim,
                mean_vec = excluded.mean_vec,
                std_vec = excluded.std_vec,
                updated_at = CURRENT_TIMESTAMP
            """,
            (DSP_DIM, pack_f32(mean), pack_f32(std)),
        )
    return mean, std


def load_dsp_stats(conn: sqlite3.Connection) -> tuple[np.ndarray, np.ndarray]:
    row = conn.execute(
        "SELECT mean_vec, std_vec FROM feature_stats WHERE stat_key = 'dsp'"
    ).fetchone()
    if row is None:
        return np.zeros(DSP_DIM, dtype=np.float32), np.ones(DSP_DIM, dtype=np.float32)
    return unpack_f32(row["mean_vec"]), unpack_f32(row["std_vec"])
