package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"rectune/backend/internal/db"
	"rectune/backend/internal/resolver"
	"rectune/backend/internal/s3client"
	"rectune/backend/internal/search"
)

type AcousticSummary struct {
	TempoBPM           float64  `json:"tempo_bpm"`
	PitchHz            float64  `json:"pitch_hz"`
	SpectralCentroidHz float64  `json:"spectral_centroid_hz"`
	DurationSec        float64  `json:"duration_sec"`
	DetectedTags       []string `json:"detected_tags"`
}

type SidecarResponse struct {
	DSPRaw          []float32       `json:"dsp_raw"`
	YAMNetVec       []float32       `json:"yamnet_vec"`
	AcousticSummary AcousticSummary `json:"acoustic_summary"`
}

type QuerySourceInfo struct {
	InputType  string `json:"input_type"` // "upload", "link", "dataset_track"
	Title      string `json:"title"`
	Artist     string `json:"artist,omitempty"`
	Source     string `json:"source,omitempty"`
	PreviewURL string `json:"preview_url,omitempty"`
	ArtworkURL string `json:"artwork_url,omitempty"`
}

type SingleSearchAPIResponse struct {
	QueryInfo       QuerySourceInfo     `json:"query_info"`
	AcousticSummary AcousticSummary     `json:"acoustic_summary"`
	Result          search.SearchResult `json:"result"`
}

type CompareSearchAPIResponse struct {
	QueryInfo       QuerySourceInfo              `json:"query_info"`
	AcousticSummary AcousticSummary              `json:"acoustic_summary"`
	Comparison      search.CompareMatrixResponse `json:"comparison"`
}

type AggregateSearchAPIResponse struct {
	QueryInfo       QuerySourceInfo                `json:"query_info"`
	AcousticSummary AcousticSummary                `json:"acoustic_summary"`
	Aggregation     search.AggregateCompareResponse `json:"aggregation"`
}

type Server struct {
	dbPath        string
	localAudioDir string
	extractorURL  string
	frontendDist  string
	engine        *search.Engine
	s3Mgr         *s3client.Manager
	linkResolver  *resolver.Resolver
	httpClient    *http.Client
}

func getenv(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

// resolveRepoPath allows running `go run ./cmd/server` from either the repo root or `backend/`.
func resolveRepoPath(p string) string {
	if _, err := os.Stat(p); err == nil {
		return p
	}
	parentCandidate := filepath.Clean(filepath.Join("..", p))
	if _, err := os.Stat(parentCandidate); err == nil {
		return parentCandidate
	}
	return p
}

func main() {
	port := getenv("PORT", "8090")
	dbPath := resolveRepoPath(getenv("DB_PATH", "./data/rectune.db"))
	localAudioDir := resolveRepoPath(getenv("LOCAL_AUDIO_DIR", "./data/audio"))
	extractorURL := strings.TrimRight(getenv("EXTRACTOR_URL", "http://127.0.0.1:8001"), "/")
	frontendDist := resolveRepoPath(getenv("FRONTEND_DIST", "./frontend/dist"))
	awsRegion := getenv("AWS_REGION", "us-east-1")
	s3Bucket := getenv("S3_BUCKET", "")
	s3DBKey := getenv("S3_DB_KEY", "db/rectune.db")
	presignTTL, _ := strconv.Atoi(getenv("S3_PRESIGN_TTL_SECONDS", "3600"))

	ctx := context.Background()
	s3Mgr, err := s3client.NewManager(ctx, awsRegion, s3Bucket, s3DBKey, presignTTL)
	if err != nil {
		log.Printf("[warn] S3 initialization warning: %v", err)
	}
	if s3Mgr != nil && s3Mgr.Enabled() {
		log.Printf("S3 integration enabled (bucket=%s). Checking DB snapshot...", s3Bucket)
		if err := s3Mgr.BootstrapDBIfMissing(ctx, dbPath); err != nil {
			log.Printf("[warn] S3 DB bootstrap skipped/failed: %v", err)
		}
	}

	var idxData *db.IndexData
	if _, err := os.Stat(dbPath); err == nil {
		idxData, err = db.LoadIndex(dbPath)
		if err != nil {
			log.Printf("[warn] Failed to load SQLite index from %s: %v", dbPath, err)
		} else {
			log.Printf("Loaded %d multimedia tracks into Go vector memory index", len(idxData.Tracks))
		}
	} else {
		log.Printf("[warn] SQLite database %s not found yet; starting with empty index (POST /api/reload once ingested)", dbPath)
	}

	srv := &Server{
		dbPath:        dbPath,
		localAudioDir: localAudioDir,
		extractorURL:  extractorURL,
		frontendDist:  frontendDist,
		engine:        search.NewEngine(idxData),
		s3Mgr:         s3Mgr,
		linkResolver:  resolver.New(),
		httpClient: &http.Client{
			Timeout: 45 * time.Second,
		},
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/api/health", srv.handleHealth)
	mux.HandleFunc("/api/stats", srv.handleStats)
	mux.HandleFunc("/api/tracks", srv.handleListTracks)
	mux.HandleFunc("/api/audio/", srv.handleLocalAudio)
	mux.HandleFunc("/api/search", srv.handleSearch)
	mux.HandleFunc("/api/search/compare", srv.handleCompare)
	mux.HandleFunc("/api/search/aggregate", srv.handleAggregate)
	mux.HandleFunc("/api/reload", srv.handleReload)
	mux.HandleFunc("/", srv.handleSPA)

	addr := ":" + port
	log.Printf("Rec-Tune Go server listening on http://localhost%s (extractor=%s)", addr, extractorURL)
	if err := http.ListenAndServe(addr, withCORS(mux)); err != nil {
		log.Fatalf("server error: %v", err)
	}
}

func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func (s *Server) decorateTrackAudioURL(ctx context.Context, tr *db.Track) {
	if s.s3Mgr != nil && s.s3Mgr.Enabled() && tr.S3Key != "" {
		if presigned, err := s.s3Mgr.PresignAudioURL(ctx, tr.S3Key); err == nil && presigned != "" {
			tr.AudioURL = presigned
			return
		}
	}
	tr.AudioURL = "/api/audio/" + tr.TrackID
}

func (s *Server) decorateSearchResult(ctx context.Context, res *search.SearchResult) {
	for i := range res.Neighbors {
		s.decorateTrackAudioURL(ctx, &res.Neighbors[i].Track)
	}
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	sidecarOK := false
	req, _ := http.NewRequestWithContext(r.Context(), http.MethodGet, s.extractorURL+"/health", nil)
	if resp, err := s.httpClient.Do(req); err == nil {
		resp.Body.Close()
		sidecarOK = resp.StatusCode == http.StatusOK
	}
	stats := s.engine.Stats()
	writeJSON(w, http.StatusOK, map[string]any{
		"status":         "ok",
		"indexed_tracks": stats.TotalTracks,
		"sidecar_ready":  sidecarOK,
		"s3_enabled":     s.s3Mgr != nil && s.s3Mgr.Enabled(),
	})
}

func (s *Server) handleStats(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, s.engine.Stats())
}

func (s *Server) handleListTracks(w http.ResponseWriter, r *http.Request) {
	limit, _ := strconv.Atoi(r.URL.Query().Get("limit"))
	genre := strings.TrimSpace(r.URL.Query().Get("genre"))
	q := strings.TrimSpace(r.URL.Query().Get("q"))
	tracks, totalMatching := s.engine.ListSampleTracks(limit, genre, q)
	for i := range tracks {
		s.decorateTrackAudioURL(r.Context(), &tracks[i])
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"tracks":         tracks,
		"total_matching": totalMatching,
	})
}

func (s *Server) handleLocalAudio(w http.ResponseWriter, r *http.Request) {
	trackID := strings.TrimPrefix(r.URL.Path, "/api/audio/")
	trackID = strings.TrimSpace(trackID)
	if trackID == "" || strings.ContainsAny(trackID, `/\..`) {
		writeError(w, http.StatusBadRequest, "invalid track id")
		return
	}

	it, ok := s.engine.GetTrackByID(trackID)
	if !ok {
		writeError(w, http.StatusNotFound, "track not found")
		return
	}

	if s.s3Mgr != nil && s.s3Mgr.Enabled() && it.Track.S3Key != "" {
		if presigned, err := s.s3Mgr.PresignAudioURL(r.Context(), it.Track.S3Key); err == nil && presigned != "" {
			http.Redirect(w, r, presigned, http.StatusTemporaryRedirect)
			return
		}
	}

	ext := it.Track.PreviewFormat
	if ext == "" {
		ext = "mp3"
	}
	candidate := filepath.Join(s.localAudioDir, trackID+"."+ext)
	if _, err := os.Stat(candidate); err != nil && it.Track.LocalAudioPath != "" {
		candidate = filepath.Clean(it.Track.LocalAudioPath)
	}
	if _, err := os.Stat(candidate); err != nil {
		writeError(w, http.StatusNotFound, "local audio preview file not found")
		return
	}
	http.ServeFile(w, r, candidate)
}

func (s *Server) handleReload(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "POST required")
		return
	}
	idxData, err := db.LoadIndex(s.dbPath)
	if err != nil {
		writeError(w, http.StatusInternalServerError, fmt.Sprintf("reload failed: %v", err))
		return
	}
	s.engine.ReplaceData(idxData)
	writeJSON(w, http.StatusOK, map[string]any{
		"status":         "reloaded",
		"indexed_tracks": len(idxData.Tracks),
	})
}

type parsedQuery struct {
	dspStd         []float32
	yamnetVec      []float32
	queryInfo      QuerySourceInfo
	acoustic       AcousticSummary
	feature        search.FeatureType
	metric         search.MetricType
	weights        search.StreamWeights
	topK           int
	excludeTrackID string
}

func (s *Server) extractQueryVectors(r *http.Request) (*parsedQuery, int, error) {
	if r.Method != http.MethodPost {
		return nil, http.StatusMethodNotAllowed, errors.New("POST required")
	}

	var (
		featureStr string
		metricStr  string
		topKStr    string
		urlOrQuery string
		trackID    string
		audioBytes []byte
		filename   string
		weights    = search.DefaultStreamWeights()
	)

	ct := r.Header.Get("Content-Type")
	if strings.Contains(ct, "multipart/form-data") {
		if err := r.ParseMultipartForm(32 << 20); err != nil {
			return nil, http.StatusBadRequest, fmt.Errorf("invalid multipart form: %w", err)
		}
		featureStr = r.FormValue("feature")
		metricStr = r.FormValue("metric")
		topKStr = r.FormValue("top_k")
		urlOrQuery = strings.TrimSpace(r.FormValue("url"))
		trackID = strings.TrimSpace(r.FormValue("track_id"))
		parseFormWeight := func(k string, dst *float64) {
			if s := strings.TrimSpace(r.FormValue(k)); s != "" {
				if v, err := strconv.ParseFloat(s, 64); err == nil && v >= 0 {
					*dst = v
				}
			}
		}
		parseFormWeight("w_yamnet", &weights.YAMNet)
		parseFormWeight("w_timbre", &weights.Timbre)
		parseFormWeight("w_harmony", &weights.Harmony)
		parseFormWeight("w_rhythm", &weights.Rhythm)

		file, header, err := r.FormFile("file")
		if err == nil {
			defer file.Close()
			data, readErr := io.ReadAll(io.LimitReader(file, 30<<20))
			if readErr != nil {
				return nil, http.StatusBadRequest, fmt.Errorf("failed reading uploaded file: %w", readErr)
			}
			audioBytes = data
			filename = header.Filename
		}
	} else {
		var body struct {
			URL     string                `json:"url"`
			TrackID string                `json:"track_id"`
			Feature string                `json:"feature"`
			Metric  string                `json:"metric"`
			TopK    int                   `json:"top_k"`
			Weights *search.StreamWeights `json:"weights,omitempty"`
		}
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&body); err != nil {
			return nil, http.StatusBadRequest, fmt.Errorf("invalid JSON payload: %w", err)
		}
		urlOrQuery = strings.TrimSpace(body.URL)
		trackID = strings.TrimSpace(body.TrackID)
		featureStr = body.Feature
		metricStr = body.Metric
		if body.TopK > 0 {
			topKStr = strconv.Itoa(body.TopK)
		}
		if body.Weights != nil {
			weights = *body.Weights
		}
	}

	feature := search.FeatureType(strings.ToLower(strings.TrimSpace(featureStr)))
	if feature == "" {
		feature = search.FeatureYAMNet
	}
	metric := search.MetricType(strings.ToLower(strings.TrimSpace(metricStr)))
	if metric == "" {
		metric = search.MetricCosine
	}
	topK, _ := strconv.Atoi(topKStr)
	if topK <= 0 {
		topK = 12
	}

	// Path 1: Query-by-example using an already-indexed dataset track (0ms extraction!)
	if trackID != "" {
		it, ok := s.engine.GetTrackByID(trackID)
		if !ok {
			return nil, http.StatusNotFound, fmt.Errorf("dataset track %q not found", trackID)
		}
		trCopy := it.Track
		s.decorateTrackAudioURL(r.Context(), &trCopy)
		return &parsedQuery{
			dspStd:    it.DSPVec,
			yamnetVec: it.YAMNetVec,
			queryInfo: QuerySourceInfo{
				InputType:  "dataset_track",
				Title:      trCopy.TrackName,
				Artist:     trCopy.ArtistNames,
				Source:     "indexed_dataset",
				PreviewURL: trCopy.AudioURL,
			},
			acoustic: AcousticSummary{
				TempoBPM:           trCopy.ExtractedTempo,
				PitchHz:            trCopy.ExtractedPitchHz,
				SpectralCentroidHz: trCopy.SpectralCentroid,
				DurationSec:        30.0,
				DetectedTags:       trCopy.MainGenres,
			},
			feature:        feature,
			metric:         metric,
			weights:        weights,
			topK:           topK,
			excludeTrackID: trackID,
		}, http.StatusOK, nil
	}

	// Path 2: Uploaded audio file OR resolved song link / query
	var qInfo QuerySourceInfo
	if len(audioBytes) > 0 {
		qInfo = QuerySourceInfo{
			InputType: "upload",
			Title:     filename,
			Source:    "user_audio_upload",
		}
	} else if urlOrQuery != "" {
		resolved, err := s.linkResolver.ResolveInput(r.Context(), urlOrQuery)
		if err != nil {
			return nil, http.StatusUnprocessableEntity, err
		}
		audioBytes = resolved.AudioBytes
		filename = resolved.Filename
		qInfo = QuerySourceInfo{
			InputType:  "link",
			Title:      resolved.Title,
			Artist:     resolved.Artist,
			Source:     resolved.Source,
			PreviewURL: resolved.PreviewURL,
			ArtworkURL: resolved.ArtworkURL,
		}
	} else {
		return nil, http.StatusBadRequest, errors.New("provide an audio file upload, a song URL/query, or a dataset track_id")
	}

	sidecarRes, err := s.callExtractorSidecar(r.Context(), audioBytes, filename)
	if err != nil {
		return nil, http.StatusBadGateway, err
	}
	dspStd, err := s.engine.StandardizeDSP(sidecarRes.DSPRaw)
	if err != nil {
		return nil, http.StatusInternalServerError, err
	}
	yamCentered, err := s.engine.CenterYAMNet(sidecarRes.YAMNetVec)
	if err != nil {
		return nil, http.StatusInternalServerError, err
	}

	return &parsedQuery{
		dspStd:    dspStd,
		yamnetVec: yamCentered,
		queryInfo: qInfo,
		acoustic:  sidecarRes.AcousticSummary,
		feature:   feature,
		metric:    metric,
		weights:   weights,
		topK:      topK,
	}, http.StatusOK, nil
}

func (s *Server) callExtractorSidecar(ctx context.Context, audioBytes []byte, filename string) (*SidecarResponse, error) {
	if filename == "" {
		filename = "query.mp3"
	}
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	fw, err := mw.CreateFormFile("file", filepath.Base(filename))
	if err != nil {
		return nil, err
	}
	if _, err := fw.Write(audioBytes); err != nil {
		return nil, err
	}
	if err := mw.Close(); err != nil {
		return nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.extractorURL+"/extract", &buf)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())

	resp, err := s.httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("audio feature extractor sidecar unreachable (%s): %w", s.extractorURL, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		rawErr, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, fmt.Errorf("feature extraction failed (HTTP %d): %s", resp.StatusCode, strings.TrimSpace(string(rawErr)))
	}

	var out SidecarResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, fmt.Errorf("decode sidecar response: %w", err)
	}
	return &out, nil
}

func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request) {
	pq, status, err := s.extractQueryVectors(r)
	if err != nil {
		writeError(w, status, err.Error())
		return
	}
	res, err := s.engine.Query(pq.dspStd, pq.yamnetVec, pq.feature, pq.metric, pq.topK, pq.excludeTrackID)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	s.decorateSearchResult(r.Context(), &res)
	writeJSON(w, http.StatusOK, SingleSearchAPIResponse{
		QueryInfo:       pq.queryInfo,
		AcousticSummary: pq.acoustic,
		Result:          res,
	})
}

func (s *Server) handleCompare(w http.ResponseWriter, r *http.Request) {
	pq, status, err := s.extractQueryVectors(r)
	if err != nil {
		writeError(w, status, err.Error())
		return
	}
	comp, err := s.engine.CompareAll(pq.dspStd, pq.yamnetVec, pq.topK, pq.excludeTrackID)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	for k, run := range comp.Runs {
		s.decorateSearchResult(r.Context(), &run)
		comp.Runs[k] = run
	}
	writeJSON(w, http.StatusOK, CompareSearchAPIResponse{
		QueryInfo:       pq.queryInfo,
		AcousticSummary: pq.acoustic,
		Comparison:      comp,
	})
}

func (s *Server) handleAggregate(w http.ResponseWriter, r *http.Request) {
	pq, status, err := s.extractQueryVectors(r)
	if err != nil {
		writeError(w, status, err.Error())
		return
	}
	agg, err := s.engine.CompareAggregations(pq.dspStd, pq.yamnetVec, pq.weights, pq.topK, pq.excludeTrackID)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	for k, run := range agg.Runs {
		for i := range run.Neighbors {
			s.decorateTrackAudioURL(r.Context(), &run.Neighbors[i].Track)
		}
		agg.Runs[k] = run
	}
	writeJSON(w, http.StatusOK, AggregateSearchAPIResponse{
		QueryInfo:       pq.queryInfo,
		AcousticSummary: pq.acoustic,
		Aggregation:     agg,
	})
}

func (s *Server) handleSPA(w http.ResponseWriter, r *http.Request) {
	if strings.HasPrefix(r.URL.Path, "/api/") {
		writeError(w, http.StatusNotFound, "API endpoint not found")
		return
	}
	indexFile := filepath.Join(s.frontendDist, "index.html")
	if _, err := os.Stat(indexFile); err != nil {
		writeJSON(w, http.StatusOK, map[string]string{
			"service": "Rec-Tune Go API",
			"note":    "Frontend build not found at " + s.frontendDist + "; run `npm run build` in frontend/ or open Vite dev server.",
		})
		return
	}

	cleanRel := filepath.Clean(strings.TrimPrefix(r.URL.Path, "/"))
	if cleanRel != "." && !strings.Contains(cleanRel, "..") {
		candidate := filepath.Join(s.frontendDist, cleanRel)
		if info, err := os.Stat(candidate); err == nil && !info.IsDir() {
			http.ServeFile(w, r, candidate)
			return
		}
	}
	http.ServeFile(w, r, indexFile)
}
