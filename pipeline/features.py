"""Dual audio feature extraction: 68-D Librosa DSP + 1024-D YAMNet ONNX embeddings."""

from __future__ import annotations

import csv
import io
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf

from pipeline.db import DSP_DIM, YAMNET_DIM
from pipeline.export_yamnet_onnx import MODELS_DIR, ensure_yamnet_model

DSP_SR = 22050
YAMNET_SR = 16000
MAX_CLIP_SECONDS = 30.0


@dataclass
class ExtractionResult:
    dsp_raw: np.ndarray        # float32[68] unstandardized
    yamnet_vec: np.ndarray     # float32[1024] L2-normalized
    tempo_bpm: float
    pitch_hz: float
    spectral_centroid_hz: float
    duration_sec: float
    detected_tags: list[str]


def _decode_with_ffmpeg(raw_bytes: bytes, target_sr: int, suffix: str = ".audio") -> np.ndarray:
    """Decode any audio container (.m4a, .aac, .mp3, .webm, etc.) to mono float32 PCM via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found to decode compressed audio format")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)

    try:
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(tmp_path),
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True, timeout=30)
        y = np.frombuffer(proc.stdout, dtype="<f4").copy()
        if y.size == 0:
            raise ValueError("Decoded empty audio stream")
        return y
    finally:
        tmp_path.unlink(missing_ok=True)


def load_audio_mono(
    source: Path | str | bytes,
    target_sr: int = DSP_SR,
    filename_hint: str = "clip.mp3",
    max_seconds: float = MAX_CLIP_SECONDS,
) -> np.ndarray:
    """Load audio from path or bytes, resample to target_sr, and crop middle 30s if longer."""
    suffix = Path(filename_hint).suffix.lower() or ".mp3"
    if isinstance(source, (Path, str)):
        p = Path(source)
        suffix = p.suffix.lower() or suffix
        raw_bytes = p.read_bytes()
    else:
        raw_bytes = source

    y: np.ndarray | None = None
    # Fast path via soundfile (supports WAV, FLAC, OGG, MP3 via libsndfile)
    if suffix not in {".m4a", ".aac", ".mp4", ".webm"}:
        try:
            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if sr != target_sr:
                data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
            y = np.asarray(data, dtype=np.float32)
        except Exception:
            y = None

    if y is None:
        y = _decode_with_ffmpeg(raw_bytes, target_sr=target_sr, suffix=suffix)

    # Crop middle window if track exceeds max_seconds (e.g., full song upload)
    max_samples = int(max_seconds * target_sr)
    if y.size > max_samples:
        start = (y.size - max_samples) // 2
        y = y[start : start + max_samples]

    # Peak normalize lightly if signal is non-silent
    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


def extract_dsp_68(y: np.ndarray, sr: int = DSP_SR) -> tuple[np.ndarray, float, float, float]:
    """
    Extract 68-D handcrafted DSP feature vector:
      - 20 MFCC means + 20 MFCC stds (40)
      - 12 Chroma STFT means (12)
      - 7 Spectral Contrast means (7)
      - Spectral Centroid, Bandwidth, Rolloff, ZCR mean + std (8)
      - Tempo BPM (1)
    Total = 68 dimensions.
    """
    if y.size < sr // 2:
        y = np.pad(y, (0, max(0, sr - y.size)))

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))

    # 1. Timbral: 20 MFCCs (40 dims)
    mel = librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=128)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=20)
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # 2. Harmonic: 12 Chroma bins (12 dims)
    chroma = librosa.feature.chroma_stft(S=S, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    # 3. Spectral peak-to-valley richness: 7 Spectral Contrast bands (7 dims)
    contrast = librosa.feature.spectral_contrast(S=S, sr=sr)
    contrast_mean = np.mean(contrast, axis=1)

    # 4. Brightness & percussiveness descriptors (8 dims)
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=512)[0]

    desc = np.array(
        [
            np.mean(centroid),
            np.std(centroid),
            np.mean(bandwidth),
            np.std(bandwidth),
            np.mean(rolloff),
            np.std(rolloff),
            np.mean(zcr),
            np.std(zcr),
        ],
        dtype=np.float32,
    )

    # 5. Rhythmic: Tempo BPM (1 dim)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=512)
    tempo_val = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, hop_length=512)
    tempo_bpm = float(np.atleast_1d(tempo_val)[0])

    # Estimate median fundamental pitch (F0) via YIN for UI & future emotion features
    try:
        f0 = librosa.yin(y, fmin=65.0, fmax=1046.0, sr=sr, hop_length=1024)
        valid_f0 = f0[np.isfinite(f0) & (f0 > 65.0) & (f0 < 1040.0)]
        pitch_hz = float(np.median(valid_f0)) if valid_f0.size > 0 else 0.0
    except Exception:
        pitch_hz = 0.0

    vec = np.concatenate(
        [
            mfcc_mean,
            mfcc_std,
            chroma_mean,
            contrast_mean,
            desc,
            np.array([tempo_bpm], dtype=np.float32),
        ]
    ).astype(np.float32)

    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    assert vec.shape == (DSP_DIM,), f"Expected {DSP_DIM}-D DSP vector, got {vec.shape}"
    return vec, tempo_bpm, pitch_hz, float(np.mean(centroid))


class AudioFeatureExtractor:
    """Warm reusable extractor holding the ONNX Runtime session in memory."""

    def __init__(self, onnx_path: Path | None = None) -> None:
        self.onnx_path = onnx_path or ensure_yamnet_model()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.class_names = self._load_class_names(MODELS_DIR / "yamnet_class_map.csv")

    @staticmethod
    def _load_class_names(csv_path: Path) -> list[str]:
        if not csv_path.exists():
            return []
        names: list[str] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                names.append(row.get("display_name", ""))
        return names

    def extract_yamnet(self, y_22k: np.ndarray) -> tuple[np.ndarray, list[str]]:
        y_16k = librosa.resample(y_22k, orig_sr=DSP_SR, target_sr=YAMNET_SR).astype(np.float32)
        y_16k = np.clip(y_16k, -1.0, 1.0)
        if y_16k.size < YAMNET_SR:
            y_16k = np.pad(y_16k, (0, YAMNET_SR - y_16k.size))

        scores, embeddings, _ = self.session.run(None, {self.input_name: y_16k})
        # Mean-pool frame-level 1024-D embeddings across the clip and L2-normalize
        emb_mean = np.mean(embeddings, axis=0).astype(np.float32)
        norm = float(np.linalg.norm(emb_mean))
        if norm > 1e-8:
            emb_mean = emb_mean / norm

        assert emb_mean.shape == (YAMNET_DIM,), f"Expected {YAMNET_DIM}-D YAMNet, got {emb_mean.shape}"

        # Top semantic audio/instrument tags (skipping generic 'Music' at index 137)
        tags: list[str] = []
        if self.class_names and scores.shape[1] == len(self.class_names):
            mean_scores = np.mean(scores, axis=0)
            top_indices = np.argsort(mean_scores)[::-1]
            skip = {"Music", "Silence", "Sound effect", "Inside, small room"}
            for idx in top_indices:
                label = self.class_names[int(idx)]
                if label and label not in skip and float(mean_scores[idx]) > 0.03:
                    tags.append(label)
                if len(tags) >= 5:
                    break
        return emb_mean, tags

    def extract(
        self,
        source: Path | str | bytes,
        filename_hint: str = "clip.mp3",
    ) -> ExtractionResult:
        y = load_audio_mono(source, target_sr=DSP_SR, filename_hint=filename_hint)
        duration_sec = float(y.size) / DSP_SR
        dsp_raw, tempo_bpm, pitch_hz, centroid_hz = extract_dsp_68(y, sr=DSP_SR)
        yamnet_vec, tags = self.extract_yamnet(y)
        return ExtractionResult(
            dsp_raw=dsp_raw,
            yamnet_vec=yamnet_vec,
            tempo_bpm=round(tempo_bpm, 2),
            pitch_hz=round(pitch_hz, 2),
            spectral_centroid_hz=round(centroid_hz, 2),
            duration_sec=round(duration_sec, 2),
            detected_tags=tags,
        )
