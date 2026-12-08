"""Warm FastAPI sidecar service for low-latency audio feature extraction (127.0.0.1:8001)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, HTTPException, UploadFile

from pipeline.features import AudioFeatureExtractor

extractor: AudioFeatureExtractor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global extractor
    extractor = AudioFeatureExtractor()
    yield
    extractor = None


app = FastAPI(title="Rec-Tune Audio Feature Sidecar", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": extractor is not None}


@app.post("/extract")
async def extract_audio_features(file: UploadFile = File(...)) -> dict:
    if extractor is None:
        raise HTTPException(status_code=503, detail="Extractor not initialized")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio payload")
    if len(raw_bytes) > 30 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio file exceeds 30 MB limit")

    try:
        res = extractor.extract(raw_bytes, filename_hint=file.filename or "query.mp3")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to decode or analyze audio: {exc}") from exc

    return {
        "dsp_raw": res.dsp_raw.tolist(),
        "yamnet_vec": res.yamnet_vec.tolist(),
        "acoustic_summary": {
            "tempo_bpm": res.tempo_bpm,
            "pitch_hz": res.pitch_hz,
            "spectral_centroid_hz": res.spectral_centroid_hz,
            "duration_sec": res.duration_sec,
            "detected_tags": res.detected_tags,
        },
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("EXTRACTOR_PORT", "8001"))
    host = os.environ.get("EXTRACTOR_HOST", "127.0.0.1")
    uvicorn.run(app, host=host, port=port, workers=1, log_level="info")
