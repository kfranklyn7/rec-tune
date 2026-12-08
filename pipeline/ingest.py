"""
High-Throughput Parallel Multimedia Dataset Ingestion Pipeline for Rec-Tune.

- Reads the Kaggle Top 10k Spotify Songs dataset (~9,900 valid music tracks across 17 main genres & 1,276 sub-genres)
- Uses a rate-limit-aware concurrent I/O pool (Deezer ISRC + Search + iTunes fallback) paired with a multi-process
  CPU worker pool (Librosa 68-D DSP + YAMNet 1024-D ONNX)
- Commits batched transactions to SQLite WAL (data/rectune.db), updates dataset-wide Z-score stats,
  and triggers live hot-reloads on the running Go server (/api/reload) every 250 tracks
- Supports optional AWS S3 audio + DB snapshot upload (--upload-s3 / --sync-s3-only)
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
import json
import math
import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import kagglehub
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from pipeline.db import (
    DEFAULT_DB_PATH,
    ROOT_DIR,
    compute_emotion_quadrant,
    connect_db,
    pack_f32,
    recompute_and_standardize_dsp,
)
from pipeline.export_yamnet_onnx import ensure_yamnet_model
from pipeline.features import AudioFeatureExtractor

AUDIO_DIR = ROOT_DIR / "data" / "audio"
NOISE_SUBGENRES = {
    "white noise",
    "color noise",
    "sleep",
    "rain",
    "binaural",
    "ocean",
    "lullaby",
    "asmr",
}

# Process-local warm extractor for multiprocessing workers
_WORKER_EXTRACTOR: AudioFeatureExtractor | None = None


def _init_extract_worker() -> None:
    global _WORKER_EXTRACTOR
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _WORKER_EXTRACTOR = AudioFeatureExtractor()


def _extract_audio_worker(audio_path_str: str) -> tuple[bytes, bytes, float, float, float]:
    global _WORKER_EXTRACTOR
    if _WORKER_EXTRACTOR is None:
        _init_extract_worker()
    assert _WORKER_EXTRACTOR is not None
    p = Path(audio_path_str)
    feat = _WORKER_EXTRACTOR.extract(p, filename_hint=p.name)
    return (
        pack_f32(feat.dsp_raw),
        pack_f32(feat.yamnet_vec),
        feat.tempo_bpm,
        feat.pitch_hz,
        feat.spectral_centroid_hz,
    )


class RateLimiter:
    """Thread-safe pacer enforcing a steady maximum request rate."""

    def __init__(self, rate_per_sec: float) -> None:
        self.interval = 1.0 / max(rate_per_sec, 0.05)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_for = self._next_allowed - now
                self._next_allowed += self.interval
            else:
                sleep_for = 0.0
                self._next_allowed = now + self.interval
        if sleep_for > 0:
            time.sleep(sleep_for)


def find_kaggle_dataset_dir() -> Path:
    cache_root = (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "serkantysz"
        / "annas-archive-top-10k-spotify-songs-metadata-2025"
    )
    if cache_root.exists():
        matches = sorted(cache_root.rglob("songs.csv"))
        if matches:
            return matches[-1].parent
    dl_path = Path(
        kagglehub.dataset_download("serkantysz/annas-archive-top-10k-spotify-songs-metadata-2025")
    )
    return dl_path / "data"


def parse_csv_list(val: Any, sep: str = ",") -> list[str]:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return []
    items = [x.strip() for x in str(val).split(sep)]
    return [x for x in items if x]


def clean_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def clean_int(val: Any) -> int | None:
    f = clean_float(val)
    return int(round(f)) if f is not None else None


def stratified_select_tracks(songs_df: pd.DataFrame, target_pool: int) -> list[dict[str, Any]]:
    """Round-robin select tracks across all main genres so minority genres are well represented."""
    genre_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sorted_df = songs_df.sort_values(by="popularity", ascending=False)

    for row in sorted_df.to_dict(orient="records"):
        main_genres = parse_csv_list(row.get("main_genres"), ",")
        sub_genres = parse_csv_list(row.get("artist_genres"), ",")
        if not main_genres:
            continue
        if any(sg.lower() in NOISE_SUBGENRES for sg in sub_genres):
            continue
        row["_main_genres"] = main_genres
        row["_sub_genres"] = sub_genres
        for g in main_genres:
            genre_buckets[g].append(row)

    ordered_genres = sorted(genre_buckets.keys(), key=lambda g: len(genre_buckets[g]))
    cursors = {g: 0 for g in ordered_genres}
    seen_ids: set[str] = set()
    selected: list[dict[str, Any]] = []

    while len(selected) < target_pool:
        added_in_round = False
        for g in ordered_genres:
            bucket = genre_buckets[g]
            while cursors[g] < len(bucket):
                cand = bucket[cursors[g]]
                cursors[g] += 1
                tid = str(cand["track_id"])
                if tid not in seen_ids:
                    seen_ids.add(tid)
                    selected.append(cand)
                    added_in_round = True
                    break
            if len(selected) >= target_pool:
                break
        if not added_in_round:
            break

    return selected


def _deezer_get_json(
    session: requests.Session,
    limiter: RateLimiter,
    url: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Query Deezer API with rate limiting and automatic retry on quota code 4."""
    for attempt in range(3):
        limiter.acquire()
        try:
            resp = session.get(url, params=params, timeout=10)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code != 200:
                return None
            data = resp.json()
            err = data.get("error")
            if isinstance(err, dict):
                # Code 4 = Deezer 50 req / 5s quota exceeded -> backoff and retry
                if err.get("code") == 4:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return None
            return data
        except requests.RequestException:
            time.sleep(0.5 * (attempt + 1))
    return None


def resolve_preview_url(
    session: requests.Session,
    deezer_limiter: RateLimiter,
    itunes_limiter: RateLimiter,
    isrc: str | None,
    track_name: str,
    primary_artist: str,
) -> tuple[str, str, str] | None:
    """Resolve a 30-second audio preview URL: (preview_url, source_name, ext) or None."""
    # 1. Exact ISRC lookup on Deezer API
    if isrc and isinstance(isrc, str) and len(isrc.strip()) >= 8:
        data = _deezer_get_json(
            session,
            deezer_limiter,
            f"https://api.deezer.com/2.0/track/isrc:{isrc.strip()}",
        )
        if data and data.get("preview"):
            return data["preview"], "deezer_isrc", "mp3"

    # 2. Deezer search query fallback
    q = f'artist:"{primary_artist}" track:"{track_name}"'
    data = _deezer_get_json(
        session,
        deezer_limiter,
        "https://api.deezer.com/search",
        params={"q": q, "limit": 3},
    )
    if data:
        for item in data.get("data") or []:
            if item.get("preview"):
                return item["preview"], "deezer_search", "mp3"

    # 3. iTunes Search API fallback (strictly rate-limited, used only when Deezer lacks track)
    itunes_limiter.acquire()
    try:
        term = f"{primary_artist} {track_name}"
        resp = session.get(
            "https://itunes.apple.com/search",
            params={"term": term, "media": "music", "entity": "song", "limit": 3},
            timeout=10,
        )
        if resp.status_code == 200:
            for item in resp.json().get("results") or []:
                preview = item.get("previewUrl")
                if preview:
                    ext = "m4a" if ".m4a" in preview.lower() else "mp3"
                    return preview, "itunes_search", ext
    except requests.RequestException:
        pass

    return None


def _download_candidate_audio(
    session: requests.Session,
    deezer_limiter: RateLimiter,
    itunes_limiter: RateLimiter,
    cand: dict[str, Any],
) -> tuple[dict[str, Any], Path, str, str, str] | None:
    """Resolve and download 30s preview clip to data/audio/{track_id}.{ext}."""
    track_id = str(cand["track_id"])
    # Check if already downloaded on disk from a previous interrupted run
    for existing_ext in ("mp3", "m4a"):
        cached = AUDIO_DIR / f"{track_id}.{existing_ext}"
        if cached.exists() and cached.stat().st_size >= 4096:
            return cand, cached, "cached_disk", "", existing_ext

    track_name = str(cand.get("track_name") or "").strip()
    raw_artists = str(cand.get("artist_names") or "").strip()
    artist_list = parse_csv_list(raw_artists, "|")
    primary_artist = artist_list[0] if artist_list else raw_artists
    isrc = str(cand.get("isrc") or "").strip() or None

    resolved = resolve_preview_url(
        session, deezer_limiter, itunes_limiter, isrc, track_name, primary_artist
    )
    if resolved is None:
        return None

    preview_url, source_name, ext = resolved
    local_file = AUDIO_DIR / f"{track_id}.{ext}"

    for attempt in range(2):
        try:
            dl = session.get(preview_url, timeout=15)
            if dl.status_code == 200 and len(dl.content) >= 4096:
                tmp = local_file.with_suffix(f".{ext}.tmp")
                tmp.write_bytes(dl.content)
                os.replace(tmp, local_file)
                return cand, local_file, source_name, preview_url, ext
        except Exception:
            time.sleep(0.3 * (attempt + 1))

    return None


def upload_file_to_s3(s3_client: Any, local_path: Path, bucket: str, s3_key: str) -> None:
    content_type = "audio/mp4" if local_path.suffix.lower() == ".m4a" else "audio/mpeg"
    if local_path.suffix.lower() == ".db":
        content_type = "application/octet-stream"
    s3_client.upload_file(
        str(local_path),
        bucket,
        s3_key,
        ExtraArgs={"ContentType": content_type},
    )


def sync_existing_to_s3(
    db_path: Path,
    bucket: str,
    region: str,
    s3_db_key: str,
    upload_workers: int = 16,
) -> None:
    import boto3

    s3 = boto3.client("s3", region_name=region)
    conn = connect_db(db_path)
    rows = conn.execute(
        "SELECT track_id, local_audio_path, s3_key FROM tracks WHERE local_audio_path IS NOT NULL"
    ).fetchall()
    conn.close()

    print(f"Syncing {len(rows)} audio clips + SQLite DB snapshot to s3://{bucket} ({upload_workers} threads)...")
    tasks: list[tuple[Path, str]] = []
    for r in rows:
        lp = ROOT_DIR / r["local_audio_path"]
        if lp.exists():
            tasks.append((lp, r["s3_key"] or f"audio/{lp.name}"))

    uploaded = 0
    with ThreadPoolExecutor(max_workers=upload_workers) as pool:
        futs = [pool.submit(upload_file_to_s3, s3, lp, bucket, key) for lp, key in tasks]
        for fut in futs:
            fut.result()
            uploaded += 1
            if uploaded % 250 == 0 or uploaded == len(tasks):
                print(f"  Uploaded {uploaded}/{len(tasks)} audio files to S3...")

    upload_file_to_s3(s3, db_path, bucket, s3_db_key)
    print(f"Done! Uploaded {uploaded} audio files and DB snapshot to s3://{bucket}/{s3_db_key}")


def notify_live_server_reload(reload_url: str) -> None:
    if not reload_url:
        return
    try:
        r = requests.post(reload_url, timeout=4)
        if r.status_code == 200:
            count = r.json().get("indexed_tracks")
            print(f"  [live-reload] Updated running Go server -> {count} tracks now searchable!")
    except Exception:
        pass


def commit_batch(
    conn: Any,
    batch: list[tuple[dict[str, Any], Path, str, str, str, bytes, bytes, float, float, float]],
) -> None:
    if not batch:
        return
    track_rows = []
    feat_rows = []
    for cand, local_file, source_name, preview_url, ext, dsp_blob, yam_blob, tempo, pitch, centroid in batch:
        track_id = str(cand["track_id"])
        track_name = str(cand.get("track_name") or "").strip()
        raw_artists = str(cand.get("artist_names") or "").strip()
        artist_list = parse_csv_list(raw_artists, "|")
        display_artists = ", ".join(artist_list) if artist_list else raw_artists
        isrc = str(cand.get("isrc") or "").strip() or None
        valence = clean_float(cand.get("valence"))
        energy = clean_float(cand.get("energy"))
        lyrics_raw = cand.get("lyrics")
        lyrics = (
            None
            if lyrics_raw is None or (isinstance(lyrics_raw, float) and math.isnan(lyrics_raw))
            else str(lyrics_raw)
        )

        track_rows.append(
            (
                track_id,
                clean_int(cand.get("rank")),
                track_name,
                display_artists,
                str(cand.get("album_name") or ""),
                str(cand.get("release_date") or ""),
                isrc,
                clean_int(cand.get("popularity")) or 0,
                clean_int(cand.get("duration_ms")) or 0,
                1 if bool(cand.get("explicit")) else 0,
                json.dumps(cand["_main_genres"]),
                json.dumps(cand["_sub_genres"]),
                source_name,
                preview_url,
                f"data/audio/{local_file.name}",
                f"audio/{local_file.name}",
                ext,
                tempo,
                pitch,
                centroid,
                valence,
                energy,
                clean_float(cand.get("danceability")),
                clean_float(cand.get("acousticness")),
                clean_float(cand.get("instrumentalness")),
                clean_float(cand.get("loudness")),
                clean_float(cand.get("speechiness")),
                clean_int(cand.get("key")),
                clean_int(cand.get("mode")),
                lyrics,
                compute_emotion_quadrant(valence, energy),
            )
        )
        feat_rows.append((track_id, dsp_blob, dsp_blob, yam_blob))

    with conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO tracks (
                track_id, rank, track_name, artist_names, album_name, release_date,
                isrc, popularity, duration_ms, explicit, main_genres, sub_genres,
                preview_source, preview_url, local_audio_path, s3_key, preview_format,
                extracted_tempo, extracted_pitch_hz, spectral_centroid,
                valence, energy, danceability, acousticness, instrumentalness,
                loudness, speechiness, musical_key, musical_mode,
                lyrics, emotion_quadrant
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?
            )
            """,
            track_rows,
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO track_features (track_id, dsp_raw, dsp_vec, yamnet_vec)
            VALUES (?, ?, ?, ?)
            """,
            feat_rows,
        )


def run_ingestion(
    limit: int = 10000,
    db_path: Path = DEFAULT_DB_PATH,
    io_workers: int = 12,
    cpu_workers: int = 6,
    deezer_rps: float = 8.5,
    reload_url: str = "http://127.0.0.1:8090/api/reload",
    upload_s3: bool = False,
    s3_bucket: str = "",
    aws_region: str = "us-east-1",
    s3_db_key: str = "db/rectune.db",
) -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    ensure_yamnet_model()

    conn = connect_db(db_path)
    existing_ids = {
        r["track_id"]
        for r in conn.execute("SELECT track_id FROM track_features").fetchall()
    }
    print(f"Existing indexed tracks in {db_path}: {len(existing_ids)}")
    if len(existing_ids) >= limit:
        print(f"Target limit ({limit}) already reached. Recomputing DSP stats...")
        recompute_and_standardize_dsp(conn)
        conn.close()
        notify_live_server_reload(reload_url)
        return

    data_dir = find_kaggle_dataset_dir()
    print(f"Loading Kaggle songs metadata from {data_dir} ...")
    songs_df = pd.read_csv(data_dir / "songs.csv")

    all_stratified = stratified_select_tracks(songs_df, target_pool=len(songs_df))
    remaining_candidates = [c for c in all_stratified if str(c["track_id"]) not in existing_ids]
    needed = limit - len(existing_ids)
    print(
        f"Total valid music tracks: {len(all_stratified)} | "
        f"Remaining unindexed candidates: {len(remaining_candidates)} | "
        f"Target to add: up to {needed}"
    )

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=io_workers * 2, pool_maxsize=io_workers * 2)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "RecTune-MMDB-Indexer/2.0"})

    # Preflight connectivity check
    session.get("https://api.deezer.com/2.0/track/3135556", timeout=6).raise_for_status()

    s3_client = None
    if upload_s3:
        if not s3_bucket:
            raise ValueError("--s3-bucket is required when --upload-s3 is set")
        import boto3

        s3_client = boto3.client("s3", region_name=aws_region)

    deezer_limiter = RateLimiter(rate_per_sec=deezer_rps)
    itunes_limiter = RateLimiter(rate_per_sec=0.35)

    ingested_total = len(existing_ids)
    newly_added = 0
    skipped = 0
    last_reload_at = ingested_total
    t0 = time.time()

    pending_batch: list[tuple[dict[str, Any], Path, str, str, str, bytes, bytes, float, float, float]] = []

    print(
        f"Starting parallel pipeline: {io_workers} download threads (Deezer {deezer_rps}/s) "
        f"+ {cpu_workers} feature-extraction processes..."
    )

    with (
        ThreadPoolExecutor(max_workers=io_workers) as io_pool,
        ProcessPoolExecutor(max_workers=cpu_workers, initializer=_init_extract_worker) as cpu_pool,
    ):
        cand_iter = iter(remaining_candidates)
        dl_futures: set[Future] = set()
        cpu_futures: dict[Future, tuple[dict[str, Any], Path, str, str, str]] = {}

        max_inflight_dl = io_workers * 3
        max_inflight_cpu = cpu_workers * 3

        def top_up_downloads() -> None:
            while (
                len(dl_futures) < max_inflight_dl
                and len(cpu_futures) < max_inflight_cpu
                and (ingested_total + len(pending_batch) + len(cpu_futures)) < limit
            ):
                try:
                    nxt = next(cand_iter)
                except StopIteration:
                    break
                fut = io_pool.submit(
                    _download_candidate_audio, session, deezer_limiter, itunes_limiter, nxt
                )
                dl_futures.add(fut)

        top_up_downloads()

        while dl_futures or cpu_futures:
            # Wait on whichever download OR CPU extraction finishes next
            active: set[Future] = set(dl_futures) | set(cpu_futures.keys())
            done, _ = wait(active, timeout=1.0, return_when=FIRST_COMPLETED)

            for fut in done:
                if fut in dl_futures:
                    dl_futures.remove(fut)
                    res = None
                    try:
                        res = fut.result()
                    except Exception:
                        res = None

                    if res is None:
                        skipped += 1
                    else:
                        cand, local_file, source_name, preview_url, ext = res
                        cfut = cpu_pool.submit(_extract_audio_worker, str(local_file))
                        cpu_futures[cfut] = (cand, local_file, source_name, preview_url, ext)
                else:
                    meta = cpu_futures.pop(fut)
                    cand, local_file, source_name, preview_url, ext = meta
                    try:
                        dsp_blob, yam_blob, tempo, pitch, centroid = fut.result()
                        if s3_client is not None:
                            upload_file_to_s3(s3_client, local_file, s3_bucket, f"audio/{local_file.name}")
                        pending_batch.append(
                            (
                                cand,
                                local_file,
                                source_name,
                                preview_url,
                                ext,
                                dsp_blob,
                                yam_blob,
                                tempo,
                                pitch,
                                centroid,
                            )
                        )
                    except Exception as exc:
                        print(f"  [extract-skip] {cand.get('track_name')}: {exc}")
                        local_file.unlink(missing_ok=True)
                        skipped += 1

            if len(pending_batch) >= 50:
                commit_batch(conn, pending_batch)
                ingested_total += len(pending_batch)
                newly_added += len(pending_batch)
                latest_cand = pending_batch[-1][0]
                pending_batch.clear()

                elapsed = time.time() - t0
                rate = newly_added / max(elapsed, 0.1)
                eta_min = max(0.0, (min(limit, len(all_stratified)) - ingested_total - skipped) / max(rate, 0.1)) / 60.0
                print(
                    f"  [{ingested_total} indexed | +{newly_added} new | {skipped} no-preview] "
                    f"{rate:.2f} tracks/s | ETA ~{eta_min:.1f}m | latest: {latest_cand.get('track_name')}"
                )

                if ingested_total - last_reload_at >= 250:
                    recompute_and_standardize_dsp(conn)
                    notify_live_server_reload(reload_url)
                    last_reload_at = ingested_total

            if ingested_total + len(pending_batch) >= limit:
                for dfut in dl_futures:
                    dfut.cancel()
                dl_futures.clear()
            else:
                top_up_downloads()

    if pending_batch:
        commit_batch(conn, pending_batch)
        ingested_total += len(pending_batch)
        newly_added += len(pending_batch)
        pending_batch.clear()

    mean, std = recompute_and_standardize_dsp(conn)
    elapsed_total = time.time() - t0
    print(
        f"\nCompleted ingestion in {elapsed_total/60.0:.1f} min! "
        f"Total indexed tracks: {ingested_total} (+{newly_added} added, {skipped} lacked preview; "
        f"DSP Z-score stats standardized across {len(mean)} dims)."
    )
    conn.close()
    notify_live_server_reload(reload_url)

    if s3_client is not None:
        print(f"Uploading SQLite snapshot to s3://{s3_bucket}/{s3_db_key} ...")
        upload_file_to_s3(s3_client, db_path, s3_bucket, s3_db_key)
        print("S3 DB snapshot upload complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rec-Tune parallel multimedia audio dataset indexer")
    parser.add_argument("--limit", type=int, default=10000, help="Target number of indexed songs (default: all ~9,900)")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    parser.add_argument("--io-workers", type=int, default=12, help="Concurrent preview download threads")
    parser.add_argument("--cpu-workers", type=int, default=6, help="Parallel audio feature extraction processes")
    parser.add_argument("--deezer-rps", type=float, default=8.5, help="Deezer API requests per second limit")
    parser.add_argument(
        "--reload-url",
        type=str,
        default="http://127.0.0.1:8090/api/reload",
        help="Running Go backend reload URL for live incremental updates",
    )
    parser.add_argument("--upload-s3", action="store_true", help="Upload audio clips & DB to S3 during ingestion")
    parser.add_argument("--sync-s3-only", action="store_true", help="Parallel-sync already-indexed local audio & DB to S3")
    parser.add_argument("--s3-bucket", type=str, default=os.environ.get("S3_BUCKET", ""))
    parser.add_argument("--aws-region", type=str, default=os.environ.get("AWS_REGION", "us-east-1"))
    parser.add_argument("--s3-db-key", type=str, default=os.environ.get("S3_DB_KEY", "db/rectune.db"))
    args = parser.parse_args()

    if args.sync_s3_only:
        if not args.s3_bucket:
            raise SystemExit("Error: --s3-bucket (or S3_BUCKET env var) is required for --sync-s3-only")
        sync_existing_to_s3(args.db_path, args.s3_bucket, args.aws_region, args.s3_db_key)
        return

    run_ingestion(
        limit=args.limit,
        db_path=args.db_path,
        io_workers=args.io_workers,
        cpu_workers=args.cpu_workers,
        deezer_rps=args.deezer_rps,
        reload_url=args.reload_url,
        upload_s3=args.upload_s3,
        s3_bucket=args.s3_bucket,
        aws_region=args.aws_region,
        s3_db_key=args.s3_db_key,
    )


if __name__ == "__main__":
    main()
