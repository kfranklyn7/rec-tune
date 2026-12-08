import React, { useEffect, useRef, useState } from 'react';
import type {
  AcousticSummary,
  AggregateCompareResponse,
  AggregateSearchAPIResponse,
  AggregationAlgo,
  CompareMatrixResponse,
  CompareSearchAPIResponse,
  DatasetStats,
  FeatureType,
  MetricType,
  QuerySourceInfo,
  SearchResult,
  SingleSearchAPIResponse,
  StreamWeights,
  Track,
} from './types';

type InputTab = 'link' | 'upload' | 'dataset';
type QueryMode = 'aggregate' | 'single' | 'compare';

const DEMO_QUERIES = [
  { label: 'Bryson Tiller - Exchange (YouTube)', value: 'https://www.youtube.com/watch?v=OpJywrdCaQ' },
  { label: 'Nirvana - Smells Like Teen Spirit', value: 'Nirvana - Smells Like Teen Spirit' },
  { label: 'Daft Punk - One More Time', value: 'Daft Punk - One More Time' },
  { label: 'Miles Davis - So What', value: 'Miles Davis - So What' },
  { label: 'Spotify URL (Die With A Smile)', value: 'https://open.spotify.com/track/2plbrEY59IikOBgBGLjaoe' },
];

const RUN_LABELS: Record<string, { title: string; subtitle: string }> = {
  yamnet_cosine: { title: 'YAMNet (1024-D) · Cosine', subtitle: 'Mean-Centered AudioSet CNN + Angle' },
  yamnet_euclidean: { title: 'YAMNet (1024-D) · Euclidean', subtitle: 'Mean-Centered AudioSet CNN + L2' },
  dsp_cosine: { title: 'Librosa DSP (68-D) · Cosine', subtitle: 'MFCC/Chroma/BPM + Angle' },
  dsp_euclidean: { title: 'Librosa DSP (68-D) · Euclidean', subtitle: 'MFCC/Chroma/BPM + L2' },
};

const ALGO_META: Record<AggregationAlgo, { name: string; badge: string; applicability: string }> = {
  ta: {
    name: 'Threshold Algorithm (TA)',
    badge: 'Instance Optimal (SA + RA)',
    applicability:
      'Applicable when all subsystems support both sorted streaming & random-access ID lookup; stops as soon as K-th score ≥ threshold τ.',
  },
  fa: {
    name: "Fagin's Algorithm (FA)",
    badge: 'Classic Middleware (SA + RA)',
    applicability:
      'Reads sorted streams in lockstep until K objects appear in every stream, then performs random accesses on seen candidates.',
  },
  nra: {
    name: 'No-Random-Access (NRA)',
    badge: '0 Random Accesses [W(d), B(d)]',
    applicability:
      'Applicable when subsystems prohibit random-access lookups (e.g., streaming index scans or remote APIs); certifies Top-K via lower/upper bounds.',
  },
  naive: {
    name: 'Naive Linear Scan',
    badge: 'Exhaustive Baseline',
    applicability: 'Scans 100% of all N objects across all m streams with no early termination.',
  },
};

export function App() {
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [health, setHealth] = useState<{ sidecar_ready: boolean; s3_enabled: boolean } | null>(null);

  const [inputTab, setInputTab] = useState<InputTab>('link');
  const [queryMode, setQueryMode] = useState<QueryMode>('aggregate');
  const [feature, setFeature] = useState<FeatureType>('yamnet');
  const [metric, setMetric] = useState<MetricType>('cosine');
  const [topK, setTopK] = useState<number>(12);

  const [weights, setWeights] = useState<StreamWeights>({
    yamnet: 0.45,
    timbre: 0.25,
    harmony: 0.15,
    rhythm: 0.15,
  });
  const [selectedAlgoView, setSelectedAlgoView] = useState<AggregationAlgo>('ta');

  const [urlInput, setUrlInput] = useState<string>('');
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState<string>('');
  const [lastQueriedTrackId, setLastQueriedTrackId] = useState<string>('');

  const [browseGenre, setBrowseGenre] = useState<string>('');
  const [browseSearch, setBrowseSearch] = useState<string>('');
  const [sampleTracks, setSampleTracks] = useState<Track[]>([]);
  const [totalMatching, setTotalMatching] = useState<number>(0);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string>('');

  const [queryInfo, setQueryInfo] = useState<QuerySourceInfo | null>(null);
  const [acoustic, setAcoustic] = useState<AcousticSummary | null>(null);
  const [singleResult, setSingleResult] = useState<SearchResult | null>(null);
  const [compareResult, setCompareResult] = useState<CompareMatrixResponse | null>(null);
  const [aggregateResult, setAggregateResult] = useState<AggregateCompareResponse | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playingUrl, setPlayingUrl] = useState<string>('');

  const refreshTelemetry = () => {
    fetch('/api/stats')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setStats(d))
      .catch(() => {});

    fetch('/api/health')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setHealth(d))
      .catch(() => {});
  };

  useEffect(() => {
    refreshTelemetry();
    const timer = window.setInterval(refreshTelemetry, 15000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (inputTab === 'dataset') {
      const params = new URLSearchParams({ limit: '36' });
      if (browseGenre) params.set('genre', browseGenre);
      if (browseSearch.trim()) params.set('q', browseSearch.trim());
      fetch(`/api/tracks?${params.toString()}`)
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => {
          if (d?.tracks) setSampleTracks(d.tracks);
          if (typeof d?.total_matching === 'number') setTotalMatching(d.total_matching);
        })
        .catch(() => {});
    }
  }, [inputTab, browseGenre, browseSearch, stats?.total_tracks]);

  const togglePlay = (url?: string) => {
    if (!url) return;
    if (!audioRef.current) {
      audioRef.current = new Audio();
      audioRef.current.addEventListener('ended', () => setPlayingUrl(''));
    }
    if (playingUrl === url) {
      audioRef.current.pause();
      setPlayingUrl('');
      return;
    }
    audioRef.current.src = url;
    audioRef.current.play().catch(() => {});
    setPlayingUrl(url);
  };

  const handleFileChange = (file: File | null) => {
    if (uploadPreviewUrl) {
      URL.revokeObjectURL(uploadPreviewUrl);
    }
    setUploadFile(file);
    setLastQueriedTrackId('');
    setUploadPreviewUrl(file ? URL.createObjectURL(file) : '');
  };

  const executeQuery = async (override?: { trackId?: string; customUrl?: string; mode?: QueryMode }) => {
    const activeMode = override?.mode ?? queryMode;
    const endpoint =
      activeMode === 'aggregate'
        ? '/api/search/aggregate'
        : activeMode === 'compare'
          ? '/api/search/compare'
          : '/api/search';

    const effectiveTrackId = override?.trackId ?? (override?.customUrl ? '' : lastQueriedTrackId);

    setError('');
    setLoading(true);

    try {
      let resp: Response;
      if (effectiveTrackId) {
        setLastQueriedTrackId(effectiveTrackId);
        resp = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            track_id: effectiveTrackId,
            feature,
            metric,
            top_k: topK,
            weights,
          }),
        });
      } else if (inputTab === 'upload' && !override?.customUrl) {
        if (!uploadFile) {
          throw new Error('Please choose an audio file (.mp3, .wav, .m4a, .ogg, .flac) first.');
        }
        const fd = new FormData();
        fd.append('file', uploadFile);
        fd.append('feature', feature);
        fd.append('metric', metric);
        fd.append('top_k', String(topK));
        fd.append('w_yamnet', String(weights.yamnet));
        fd.append('w_timbre', String(weights.timbre));
        fd.append('w_harmony', String(weights.harmony));
        fd.append('w_rhythm', String(weights.rhythm));
        resp = await fetch(endpoint, { method: 'POST', body: fd });
      } else {
        const target = (override?.customUrl ?? urlInput).trim();
        if (!target) {
          throw new Error('Paste a Spotify, YouTube, Apple Music, or Deezer link (or type Artist - Song).');
        }
        setLastQueriedTrackId('');
        resp = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            url: target,
            feature,
            metric,
            top_k: topK,
            weights,
          }),
        });
      }

      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload?.error || `Request failed with HTTP ${resp.status}`);
      }

      if (activeMode === 'aggregate') {
        const data = payload as AggregateSearchAPIResponse;
        setQueryInfo(data.query_info);
        setAcoustic(data.acoustic_summary);
        setAggregateResult(data.aggregation);
        setSingleResult(null);
        setCompareResult(null);
      } else if (activeMode === 'compare') {
        const data = payload as CompareSearchAPIResponse;
        setQueryInfo(data.query_info);
        setAcoustic(data.acoustic_summary);
        setCompareResult(data.comparison);
        setSingleResult(null);
        setAggregateResult(null);
      } else {
        const data = payload as SingleSearchAPIResponse;
        setQueryInfo(data.query_info);
        setAcoustic(data.acoustic_summary);
        setSingleResult(data.result);
        setCompareResult(null);
        setAggregateResult(null);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const sortedGenres = stats
    ? Object.entries(stats.main_genre_counts).sort((a, b) => b[1] - a[1])
    : [];

  const activeAggRun = aggregateResult?.runs[selectedAlgoView] ?? aggregateResult?.runs.ta ?? null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <h1>
            Rec-Tune <span className="brand-badge">MMDB Engine</span>
          </h1>
          <p>
            Multi-stream audio genre classification &amp; Top-K middleware retrieval (TA · Fagin&apos;s · NRA)
          </p>
        </div>
        <div className="telemetry-pills">
          <span className="pill">
            <span className={health?.sidecar_ready ? 'dot-ok' : 'dot-warn'} />
            Extractor: <strong>{health?.sidecar_ready ? 'Warm ONNX + Librosa' : 'Connecting...'}</strong>
          </span>
          <span className="pill">
            Indexed Audio: <strong>{stats?.total_tracks ?? 0}</strong> tracks
          </span>
          <span className="pill">
            Sub-Genres: <strong>{stats?.unique_sub_genres ?? 0}</strong>
          </span>
          <span className="pill">
            Storage: <strong>{health?.s3_enabled ? 'AWS S3 Presigned' : 'Local Cache / S3 Ready'}</strong>
          </span>
        </div>
      </header>

      <section className="panel">
        <div className="tabs-row">
          <div className="tab-group">
            <button
              className={`tab-btn ${inputTab === 'link' ? 'active' : ''}`}
              onClick={() => setInputTab('link')}
            >
              1. Song Link or Title
            </button>
            <button
              className={`tab-btn ${inputTab === 'upload' ? 'active' : ''}`}
              onClick={() => setInputTab('upload')}
            >
              2. Upload Audio File
            </button>
            <button
              className={`tab-btn ${inputTab === 'dataset' ? 'active' : ''}`}
              onClick={() => setInputTab('dataset')}
            >
              3. Browse Indexed Dataset
            </button>
          </div>

          <div className="tab-group">
            <button
              className={`tab-btn ${queryMode === 'aggregate' ? 'active' : ''}`}
              onClick={() => setQueryMode('aggregate')}
            >
              Top-K Middleware (TA · FA · NRA)
            </button>
            <button
              className={`tab-btn ${queryMode === 'single' ? 'active' : ''}`}
              onClick={() => setQueryMode('single')}
            >
              Single Vector
            </button>
            <button
              className={`tab-btn ${queryMode === 'compare' ? 'active' : ''}`}
              onClick={() => setQueryMode('compare')}
            >
              2×2 Features &amp; Metrics
            </button>
          </div>
        </div>

        {inputTab === 'link' && (
          <div className="controls-grid">
            <div>
              <div className="input-row">
                <input
                  className="text-input"
                  type="text"
                  placeholder="Paste Spotify, YouTube, Apple Music, or Deezer link — or type 'Artist - Song'..."
                  value={urlInput}
                  onChange={(e) => {
                    setUrlInput(e.target.value);
                    setLastQueriedTrackId('');
                  }}
                  onKeyDown={(e) => e.key === 'Enter' && executeQuery()}
                />
              </div>
              <div className="demo-chips">
                <span className="chip-label">Try example:</span>
                {DEMO_QUERIES.map((dq) => (
                  <button
                    key={dq.label}
                    className="chip"
                    onClick={() => {
                      setUrlInput(dq.value);
                      setLastQueriedTrackId('');
                      executeQuery({ customUrl: dq.value });
                    }}
                  >
                    {dq.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="select-group">
              {queryMode === 'single' && (
                <>
                  <label className="field-label">
                    Feature Vector
                    <select
                      className="select-input"
                      value={feature}
                      onChange={(e) => setFeature(e.target.value as FeatureType)}
                    >
                      <option value="yamnet">YAMNet ONNX (1024-D)</option>
                      <option value="dsp">Librosa DSP (68-D)</option>
                    </select>
                  </label>
                  <label className="field-label">
                    Similarity Measure
                    <select
                      className="select-input"
                      value={metric}
                      onChange={(e) => setMetric(e.target.value as MetricType)}
                    >
                      <option value="cosine">Cosine Similarity</option>
                      <option value="euclidean">Euclidean (L2)</option>
                    </select>
                  </label>
                </>
              )}
              <label className="field-label">
                Top-K
                <select
                  className="select-input"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                >
                  <option value={8}>8</option>
                  <option value={12}>12</option>
                  <option value={20}>20</option>
                </select>
              </label>
              <button className="primary-btn" disabled={loading} onClick={() => executeQuery()}>
                {loading
                  ? 'Analyzing Audio...'
                  : queryMode === 'aggregate'
                    ? 'Run TA · FA · NRA'
                    : queryMode === 'compare'
                      ? 'Run 2×2 Comparison'
                      : 'Analyze & Retrieve'}
              </button>
            </div>
          </div>
        )}

        {inputTab === 'upload' && (
          <div className="controls-grid">
            <div>
              <label className="dropzone" style={{ display: 'block' }}>
                <input
                  type="file"
                  accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac"
                  style={{ display: 'none' }}
                  onChange={(e) => handleFileChange(e.target.files?.[0] ?? null)}
                />
                {uploadFile ? (
                  <div>
                    <strong>{uploadFile.name}</strong> ({(uploadFile.size / (1024 * 1024)).toFixed(2)} MB)
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: 4 }}>
                      Middle 30-second window will be decomposed into 4 multimedia streams
                    </div>
                  </div>
                ) : (
                  <div>
                    <strong>Click to choose an audio file</strong> (.mp3, .wav, .m4a, .ogg, .flac)
                    <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: 4 }}>
                      Extracts 68-D Librosa DSP (Timbre, Harmony, Rhythm) + 1024-D YAMNet embeddings
                    </div>
                  </div>
                )}
              </label>
              {uploadPreviewUrl && (
                <audio controls src={uploadPreviewUrl} style={{ width: '100%', marginTop: 10, height: 36 }} />
              )}
            </div>

            <div className="select-group">
              <label className="field-label">
                Top-K
                <select
                  className="select-input"
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                >
                  <option value={8}>8</option>
                  <option value={12}>12</option>
                  <option value={20}>20</option>
                </select>
              </label>
              <button className="primary-btn" disabled={loading || !uploadFile} onClick={() => executeQuery()}>
                {loading ? 'Extracting Features...' : 'Analyze Uploaded Audio'}
              </button>
            </div>
          </div>
        )}

        {queryMode === 'aggregate' && inputTab !== 'dataset' && (
          <div className="weights-bar">
            <label className="weight-slider">
              <span>
                Stream 1 · Semantic YAMNet (1024-D): <strong>{weights.yamnet.toFixed(2)}</strong>
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={weights.yamnet}
                onChange={(e) => setWeights({ ...weights, yamnet: Number(e.target.value) })}
              />
            </label>
            <label className="weight-slider">
              <span>
                Stream 2 · Timbre MFCCs (40-D): <strong>{weights.timbre.toFixed(2)}</strong>
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={weights.timbre}
                onChange={(e) => setWeights({ ...weights, timbre: Number(e.target.value) })}
              />
            </label>
            <label className="weight-slider">
              <span>
                Stream 3 · Harmony Chroma/Contrast (19-D): <strong>{weights.harmony.toFixed(2)}</strong>
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={weights.harmony}
                onChange={(e) => setWeights({ ...weights, harmony: Number(e.target.value) })}
              />
            </label>
            <label className="weight-slider">
              <span>
                Stream 4 · Rhythm &amp; Dynamics (9-D): <strong>{weights.rhythm.toFixed(2)}</strong>
              </span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={weights.rhythm}
                onChange={(e) => setWeights({ ...weights, rhythm: Number(e.target.value) })}
              />
            </label>
          </div>
        )}

        {inputTab === 'dataset' && (
          <div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'center', marginBottom: 12 }}>
              <input
                className="text-input"
                type="text"
                placeholder="Search indexed tracks by song title, artist, album, or sub-genre..."
                value={browseSearch}
                onChange={(e) => setBrowseSearch(e.target.value)}
              />
              <span style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                Showing <strong>{sampleTracks.length}</strong> of <strong>{totalMatching}</strong> matching tracks
              </span>
            </div>
            <div className="demo-chips" style={{ marginBottom: 14, marginTop: 0 }}>
              <span className="chip-label">Filter by Genre:</span>
              <button
                className={`chip ${browseGenre === '' ? 'active' : ''}`}
                onClick={() => setBrowseGenre('')}
              >
                All ({stats?.total_tracks ?? 0})
              </button>
              {sortedGenres.map(([g, count]) => (
                <button
                  key={g}
                  className={`chip ${browseGenre === g ? 'active' : ''}`}
                  onClick={() => setBrowseGenre(g)}
                >
                  {g} ({count})
                </button>
              ))}
            </div>
            <div className="neighbors-grid">
              {sampleTracks.map((tr) => (
                <div key={tr.track_id} className="track-card">
                  <div>
                    <div className="track-title">{tr.track_name}</div>
                    <div className="track-artist">{tr.artist_names}</div>
                    <div className="tag-list">
                      {tr.main_genres.map((g) => (
                        <span key={g} className="tag">
                          {g}
                        </span>
                      ))}
                      {tr.sub_genres.slice(0, 2).map((sg) => (
                        <span key={sg} className="tag subgenre">
                          {sg}
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="track-actions">
                    <button
                      className={`play-btn ${playingUrl === tr.audio_url ? 'playing' : ''}`}
                      onClick={() => togglePlay(tr.audio_url)}
                    >
                      {playingUrl === tr.audio_url ? '⏸ Stop 30s' : '▶ Play 30s'}
                    </button>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <button
                        className="secondary-btn"
                        onClick={() => {
                          setQueryMode('aggregate');
                          executeQuery({ trackId: tr.track_id, mode: 'aggregate' });
                        }}
                      >
                        TA · FA · NRA
                      </button>
                      <button
                        className="secondary-btn"
                        onClick={() => {
                          setQueryMode('compare');
                          executeQuery({ trackId: tr.track_id, mode: 'compare' });
                        }}
                      >
                        2×2 Compare
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {error && <div className="error-banner">{error}</div>}

      {queryInfo && acoustic && (
        <div className="query-summary-grid">
          <div className="panel" style={{ marginBottom: 0 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 12 }}>
              <div>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                  Query Multimedia Object ({queryInfo.source || queryInfo.input_type})
                </div>
                <h2 style={{ margin: '4px 0 2px', fontSize: '1.25rem' }}>{queryInfo.title}</h2>
                {queryInfo.artist && <div className="track-artist">{queryInfo.artist}</div>}
              </div>
              {queryInfo.preview_url && (
                <button
                  className={`play-btn ${playingUrl === queryInfo.preview_url ? 'playing' : ''}`}
                  onClick={() => togglePlay(queryInfo.preview_url)}
                >
                  {playingUrl === queryInfo.preview_url ? '⏸ Stop Query' : '▶ Play Query'}
                </button>
              )}
            </div>

            <div className="acoustic-stats">
              <div className="stat-box">
                <span>Estimated Tempo</span>
                <strong>{acoustic.tempo_bpm.toFixed(1)} BPM</strong>
              </div>
              <div className="stat-box">
                <span>Median Pitch (F0)</span>
                <strong>{acoustic.pitch_hz > 0 ? `${acoustic.pitch_hz.toFixed(0)} Hz` : 'Percussive'}</strong>
              </div>
              <div className="stat-box">
                <span>Spectral Brightness</span>
                <strong>{(acoustic.spectral_centroid_hz / 1000).toFixed(2)} kHz</strong>
              </div>
            </div>

            {acoustic.detected_tags && acoustic.detected_tags.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                  Detected Acoustic / Instrument Cues:
                </span>
                <div className="tag-list">
                  {acoustic.detected_tags.map((t) => (
                    <span key={t} className="tag">
                      {t}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>

          {(singleResult || activeAggRun) && (
            <div className="panel" style={{ marginBottom: 0 }}>
              {(() => {
                const gSource = activeAggRun ?? singleResult!;
                const label = activeAggRun
                  ? `4-Stream Multi-Feature Fusion (${ALGO_META[activeAggRun.algorithm].name})`
                  : `${singleResult!.feature.toUpperCase()} · ${singleResult!.metric}`;
                const latency = activeAggRun
                  ? activeAggRun.telemetry.execution_time_ms
                  : singleResult!.query_time_ms;
                return (
                  <>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 8 }}>
                      <div>
                        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                          Prior-Calibrated k-NN Prediction ({label})
                        </span>
                        <h2 style={{ margin: '4px 0 6px', fontSize: '1.35rem', color: '#a5b4fc' }}>
                          Most Similar Genre: {gSource.predicted_genre}
                        </h2>
                      </div>
                      <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
                        Engine Time: <strong>{latency} ms</strong>
                      </span>
                    </div>

                    <div className="genre-bars">
                      {gSource.main_genres.slice(0, 5).map((g) => (
                        <div key={g.genre} className="genre-bar-row">
                          <span>{g.genre}</span>
                          <div className="bar-track">
                            <div className="bar-fill" style={{ width: `${Math.round(g.confidence * 100)}%` }} />
                          </div>
                          <strong style={{ textAlign: 'right' }}>{Math.round(g.confidence * 100)}%</strong>
                        </div>
                      ))}
                    </div>

                    {gSource.sub_genres.length > 0 && (
                      <div style={{ marginTop: 14 }}>
                        <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>Closest Sub-Genres:</span>
                        <div className="tag-list">
                          {gSource.sub_genres.slice(0, 8).map((sg) => (
                            <span key={sg.genre} className="tag subgenre">
                              {sg.genre} ({Math.round(sg.confidence * 100)}%)
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                );
              })()}
            </div>
          )}

          {compareResult && (
            <div className="panel" style={{ marginBottom: 0 }}>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                Predicted Genre Consensus Across 4 Configurations
              </span>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginTop: 10 }}>
                {Object.entries(RUN_LABELS).map(([key, meta]) => {
                  const run = compareResult.runs[key];
                  if (!run) return null;
                  return (
                    <div key={key} className="stat-box">
                      <span>{meta.title}</span>
                      <strong style={{ color: '#a5b4fc' }}>{run.predicted_genre}</strong>
                      <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)', marginTop: 2 }}>
                        Top sub-genre: {run.sub_genres[0]?.genre ?? '—'} · {run.query_time_ms} ms
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {aggregateResult && activeAggRun && (
        <section className="panel">
          <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 12, marginBottom: 14 }}>
            <div>
              <h3 style={{ margin: 0 }}>
                Fagin&apos;s Middleware Top-{aggregateResult.top_k} Aggregation Comparison (m ={' '}
                {activeAggRun.telemetry.active_streams} Sorted Audio Streams)
              </h3>
              <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: 3 }}>
                Normalized monotone weights: YAMNet <strong>{aggregateResult.weights.yamnet}</strong> · Timbre{' '}
                <strong>{aggregateResult.weights.timbre}</strong> · Harmony{' '}
                <strong>{aggregateResult.weights.harmony}</strong> · Rhythm{' '}
                <strong>{aggregateResult.weights.rhythm}</strong>
              </div>
            </div>
            <button
              className="secondary-btn"
              onClick={() => {
                setQueryMode('compare');
                executeQuery({ mode: 'compare' });
              }}
            >
              Compare vs. Single-Vector 2×2 Matrix →
            </button>
          </div>

          <div className="algo-table-wrap">
            <table className="algo-table">
              <thead>
                <tr>
                  <th>Middleware Algorithm</th>
                  <th>Depth Stopped / N</th>
                  <th>DB Pruned</th>
                  <th>Sorted Accesses</th>
                  <th>Random Accesses</th>
                  <th>Total Accesses</th>
                  <th>Stop Threshold τ</th>
                  <th>Exact Top-K Match</th>
                  <th>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {(['ta', 'fa', 'nra', 'naive'] as AggregationAlgo[]).map((aKey) => {
                  const run = aggregateResult.runs[aKey];
                  if (!run) return null;
                  const t = run.telemetry;
                  return (
                    <tr key={aKey} className={selectedAlgoView === aKey ? 'selected-row' : ''}>
                      <td>
                        <strong>{ALGO_META[aKey].name}</strong>
                        <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                          {ALGO_META[aKey].applicability}
                        </div>
                      </td>
                      <td>
                        <strong>{t.depth_scanned.toLocaleString()}</strong> / {t.total_objects.toLocaleString()}
                      </td>
                      <td style={{ color: t.depth_pruned_pct > 0 ? 'var(--emerald)' : 'var(--text-muted)' }}>
                        <strong>{t.depth_pruned_pct.toFixed(1)}%</strong>
                      </td>
                      <td>{t.sorted_accesses.toLocaleString()}</td>
                      <td style={{ color: aKey === 'nra' ? 'var(--emerald)' : 'var(--text)' }}>
                        <strong>{t.random_accesses.toLocaleString()}</strong>
                      </td>
                      <td>
                        <strong>{t.total_accesses.toLocaleString()}</strong>
                      </td>
                      <td>{aKey === 'naive' ? '—' : t.stopping_threshold.toFixed(4)}</td>
                      <td style={{ color: 'var(--emerald)' }}>
                        <strong>{Math.round(t.exact_top_k_set_agreement * 100)}%</strong>
                      </td>
                      <td>
                        <button
                          className="secondary-btn"
                          onClick={() => setSelectedAlgoView(aKey)}
                          style={
                            selectedAlgoView === aKey
                              ? { borderColor: 'var(--accent)', color: '#c7d2fe' }
                              : undefined
                          }
                        >
                          {selectedAlgoView === aKey ? 'Viewing' : 'View Top-K'}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <h4 style={{ margin: '0 0 12px' }}>
            Top-{activeAggRun.neighbors.length} Results via {ALGO_META[activeAggRun.algorithm].name}
          </h4>

          <div className="neighbors-grid">
            {activeAggRun.neighbors.map((item) => (
              <div key={item.track.track_id} className="track-card">
                <div>
                  <div className="track-card-header">
                    <span className="rank-badge">#{item.rank}</span>
                    <span className="score-pill">
                      {activeAggRun.algorithm === 'nra' && item.lower_bound !== item.upper_bound
                        ? `bounds [${item.lower_bound.toFixed(3)}, ${item.upper_bound.toFixed(3)}]`
                        : `agg ${item.aggregate_score.toFixed(4)}`}
                    </span>
                  </div>
                  <div className="track-title" style={{ marginTop: 8 }}>
                    {item.track.track_name}
                  </div>
                  <div className="track-artist">{item.track.artist_names}</div>

                  <div className="stream-mini-pills">
                    <span className="stream-pill">
                      YAMNet: {item.stream_scores.yamnet !== undefined ? item.stream_scores.yamnet.toFixed(3) : '?'}
                    </span>
                    <span className="stream-pill">
                      Timbre: {item.stream_scores.timbre !== undefined ? item.stream_scores.timbre.toFixed(3) : '?'}
                    </span>
                    <span className="stream-pill">
                      Harmony: {item.stream_scores.harmony !== undefined ? item.stream_scores.harmony.toFixed(3) : '?'}
                    </span>
                    <span className="stream-pill">
                      Rhythm: {item.stream_scores.rhythm !== undefined ? item.stream_scores.rhythm.toFixed(3) : '?'}
                    </span>
                  </div>

                  <div className="tag-list">
                    {item.track.main_genres.map((mg) => (
                      <span key={mg} className="tag">
                        {mg}
                      </span>
                    ))}
                    {item.track.sub_genres.slice(0, 3).map((sg) => (
                      <span key={sg} className="tag subgenre">
                        {sg}
                      </span>
                    ))}
                    {item.track.emotion_quadrant && (
                      <span className="tag emotion">{item.track.emotion_quadrant}</span>
                    )}
                  </div>
                </div>

                <div className="track-actions">
                  <button
                    className={`play-btn ${playingUrl === item.track.audio_url ? 'playing' : ''}`}
                    onClick={() => togglePlay(item.track.audio_url)}
                  >
                    {playingUrl === item.track.audio_url ? '⏸ Stop 30s' : '▶ Play 30s'}
                  </button>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    {item.track.extracted_tempo > 0 ? `${item.track.extracted_tempo.toFixed(0)} BPM` : ''}
                  </span>
                  <button
                    className="secondary-btn"
                    onClick={() => executeQuery({ trackId: item.track.track_id })}
                  >
                    Use as Query
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {singleResult && (
        <section className="panel">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 14 }}>
            <h3 style={{ margin: 0 }}>
              Top-{singleResult.neighbors.length} Ranked Similar Songs ({singleResult.feature.toUpperCase()} ·{' '}
              {singleResult.metric})
            </h3>
            <div style={{ display: 'flex', gap: 8 }}>
              <button
                className="secondary-btn"
                onClick={() => {
                  setQueryMode('aggregate');
                  executeQuery({ mode: 'aggregate' });
                }}
              >
                Run TA · FA · NRA Multi-Stream →
              </button>
              <button
                className="secondary-btn"
                onClick={() => {
                  setQueryMode('compare');
                  executeQuery({ mode: 'compare' });
                }}
              >
                2×2 Feature &amp; Metric Comparison →
              </button>
            </div>
          </div>

          <div className="neighbors-grid">
            {singleResult.neighbors.map((item) => (
              <div key={item.track.track_id} className="track-card">
                <div>
                  <div className="track-card-header">
                    <span className="rank-badge">#{item.rank}</span>
                    <span className="score-pill">
                      sim {item.similarity_score.toFixed(3)} · dist {item.raw_distance.toFixed(3)}
                    </span>
                  </div>
                  <div className="track-title" style={{ marginTop: 8 }}>
                    {item.track.track_name}
                  </div>
                  <div className="track-artist">{item.track.artist_names}</div>

                  <div className="tag-list">
                    {item.track.main_genres.map((mg) => (
                      <span key={mg} className="tag">
                        {mg}
                      </span>
                    ))}
                    {item.track.sub_genres.slice(0, 3).map((sg) => (
                      <span key={sg} className="tag subgenre">
                        {sg}
                      </span>
                    ))}
                    {item.track.emotion_quadrant && (
                      <span className="tag emotion">{item.track.emotion_quadrant}</span>
                    )}
                  </div>
                </div>

                <div className="track-actions">
                  <button
                    className={`play-btn ${playingUrl === item.track.audio_url ? 'playing' : ''}`}
                    onClick={() => togglePlay(item.track.audio_url)}
                  >
                    {playingUrl === item.track.audio_url ? '⏸ Stop 30s' : '▶ Play 30s'}
                  </button>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    {item.track.extracted_tempo > 0 ? `${item.track.extracted_tempo.toFixed(0)} BPM` : ''}
                  </span>
                  <button
                    className="secondary-btn"
                    onClick={() => executeQuery({ trackId: item.track.track_id })}
                  >
                    Use as Query
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {compareResult && (
        <section className="panel">
          <h3 style={{ marginTop: 0, marginBottom: 12 }}>
            Representation &amp; Similarity Measure Comparison (Top-{compareResult.top_k})
          </h3>
          <div className="compare-metrics-grid">
            {compareResult.comparisons.map((c) => (
              <div key={`${c.left_key}-${c.right_key}`} className="compare-stat-card">
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: '#c7d2fe' }}>
                  {RUN_LABELS[c.left_key]?.title ?? c.left_key} vs. {RUN_LABELS[c.right_key]?.title ?? c.right_key}
                </div>
                <div style={{ display: 'flex', gap: 14, margin: '8px 0', fontSize: '0.85rem' }}>
                  <span>
                    Overlap@K: <strong style={{ color: 'var(--cyan)' }}>{Math.round(c.overlap_at_k * 100)}%</strong> (
                    {c.shared_tracks}/{compareResult.top_k})
                  </span>
                  <span>
                    Jaccard: <strong>{c.jaccard_at_k.toFixed(2)}</strong>
                  </span>
                </div>
                <div style={{ fontSize: '0.76rem', color: c.same_top_genre ? 'var(--emerald)' : 'var(--amber)' }}>
                  {c.same_top_genre
                    ? `Both predict ${c.left_predicted}`
                    : `Genre shift: ${c.left_predicted} → ${c.right_predicted}`}
                </div>
                {c.note && (
                  <p style={{ margin: '6px 0 0', fontSize: '0.74rem', color: 'var(--text-muted)' }}>{c.note}</p>
                )}
              </div>
            ))}
          </div>

          <div className="compare-columns">
            {Object.entries(RUN_LABELS).map(([key, meta]) => {
              const run = compareResult.runs[key];
              if (!run) return null;
              return (
                <div key={key} className="compare-col">
                  <h4>{meta.title}</h4>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: 10 }}>
                    {meta.subtitle} · Predicted: <strong style={{ color: '#a5b4fc' }}>{run.predicted_genre}</strong>
                  </div>
                  {run.neighbors.map((n) => (
                    <div key={n.track.track_id} className="mini-neighbor">
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 6 }}>
                        <strong>
                          #{n.rank} {n.track.track_name}
                        </strong>
                        <span style={{ color: 'var(--emerald)', fontFamily: 'monospace' }}>
                          {n.similarity_score.toFixed(3)}
                        </span>
                      </div>
                      <div style={{ color: varStringMuted, fontSize: '0.76rem' }}>
                        {n.track.artist_names} · {n.track.main_genres.join(', ')}
                      </div>
                      <div style={{ marginTop: 5, display: 'flex', justifyContent: 'space-between' }}>
                        <button
                          className={`play-btn ${playingUrl === n.track.audio_url ? 'playing' : ''}`}
                          style={{ padding: '2px 8px', fontSize: '0.72rem' }}
                          onClick={() => togglePlay(n.track.audio_url)}
                        >
                          {playingUrl === n.track.audio_url ? '⏸ Stop' : '▶ Play'}
                        </button>
                        <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                          dist: {n.raw_distance.toFixed(3)}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}

const varStringMuted = 'var(--text-muted)';
