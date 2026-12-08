export type FeatureType = 'yamnet' | 'dsp';
export type MetricType = 'cosine' | 'euclidean';
export type AggregationAlgo = 'ta' | 'fa' | 'nra' | 'naive';

export interface Track {
  track_id: string;
  rank?: number;
  track_name: string;
  artist_names: string;
  album_name: string;
  release_date: string;
  isrc?: string;
  popularity: number;
  main_genres: string[];
  sub_genres: string[];
  preview_source?: string;
  s3_key?: string;
  preview_format: string;
  audio_url?: string;
  extracted_tempo: number;
  extracted_pitch_hz: number;
  spectral_centroid: number;
  valence?: number;
  energy?: number;
  danceability?: number;
  emotion_quadrant?: string;
}

export interface RankedNeighbor {
  rank: number;
  track: Track;
  similarity_score: number;
  raw_distance: number;
}

export interface GenreScore {
  genre: string;
  confidence: number;
  neighbor_count: number;
}

export interface SearchResult {
  feature: FeatureType;
  metric: MetricType;
  top_k: number;
  query_time_ms: number;
  predicted_genre: string;
  main_genres: GenreScore[];
  sub_genres: GenreScore[];
  neighbors: RankedNeighbor[];
}

export interface AcousticSummary {
  tempo_bpm: number;
  pitch_hz: number;
  spectral_centroid_hz: number;
  duration_sec: number;
  detected_tags: string[];
}

export interface QuerySourceInfo {
  input_type: 'upload' | 'link' | 'dataset_track';
  title: string;
  artist?: string;
  source?: string;
  preview_url?: string;
  artwork_url?: string;
}

export interface SingleSearchAPIResponse {
  query_info: QuerySourceInfo;
  acoustic_summary: AcousticSummary;
  result: SearchResult;
}

export interface PairwiseComparison {
  left_key: string;
  right_key: string;
  shared_tracks: number;
  overlap_at_k: number;
  jaccard_at_k: number;
  same_top_genre: boolean;
  left_predicted: string;
  right_predicted: string;
  note?: string;
}

export interface CompareMatrixResponse {
  top_k: number;
  runs: Record<string, SearchResult>;
  comparisons: PairwiseComparison[];
}

export interface CompareSearchAPIResponse {
  query_info: QuerySourceInfo;
  acoustic_summary: AcousticSummary;
  comparison: CompareMatrixResponse;
}

export interface StreamWeights {
  yamnet: number;
  timbre: number;
  harmony: number;
  rhythm: number;
}

export interface StreamBreakdown {
  yamnet?: number;
  timbre?: number;
  harmony?: number;
  rhythm?: number;
}

export interface AggregatedNeighbor {
  rank: number;
  track: Track;
  aggregate_score: number;
  lower_bound: number;
  upper_bound: number;
  streams_seen: number;
  stream_scores: StreamBreakdown;
}

export interface MiddlewareTelemetry {
  algorithm: AggregationAlgo;
  total_objects: number;
  active_streams: number;
  depth_scanned: number;
  depth_pruned_pct: number;
  unique_candidates_seen: number;
  sorted_accesses: number;
  random_accesses: number;
  total_accesses: number;
  stopping_threshold: number;
  execution_time_ms: number;
  exact_top_k_set_agreement: number;
}

export interface AggregationRunResult {
  algorithm: AggregationAlgo;
  top_k: number;
  weights: StreamWeights;
  predicted_genre: string;
  main_genres: GenreScore[];
  sub_genres: GenreScore[];
  telemetry: MiddlewareTelemetry;
  neighbors: AggregatedNeighbor[];
}

export interface AggregateCompareResponse {
  top_k: number;
  weights: StreamWeights;
  runs: Record<string, AggregationRunResult>;
}

export interface AggregateSearchAPIResponse {
  query_info: QuerySourceInfo;
  acoustic_summary: AcousticSummary;
  aggregation: AggregateCompareResponse;
}

export interface DatasetStats {
  total_tracks: number;
  dsp_dimensions: number;
  yamnet_dimensions: number;
  main_genre_counts: Record<string, number>;
  unique_sub_genres: number;
}
