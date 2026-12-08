package search

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"time"

	"rectune/backend/internal/db"
)

type FeatureType string
type MetricType string

const (
	FeatureDSP    FeatureType = "dsp"
	FeatureYAMNet FeatureType = "yamnet"

	MetricCosine    MetricType = "cosine"
	MetricEuclidean MetricType = "euclidean"
)

type RankedNeighbor struct {
	Rank            int      `json:"rank"`
	Track           db.Track `json:"track"`
	SimilarityScore float64  `json:"similarity_score"`
	RawDistance     float64  `json:"raw_distance"`
}

type GenreScore struct {
	Genre         string  `json:"genre"`
	Confidence    float64 `json:"confidence"`
	NeighborCount int     `json:"neighbor_count"`
}

type SearchResult struct {
	Feature        FeatureType      `json:"feature"`
	Metric         MetricType       `json:"metric"`
	TopK           int              `json:"top_k"`
	QueryTimeMs    float64          `json:"query_time_ms"`
	PredictedGenre string           `json:"predicted_genre"`
	MainGenres     []GenreScore     `json:"main_genres"`
	SubGenres      []GenreScore     `json:"sub_genres"`
	Neighbors      []RankedNeighbor `json:"neighbors"`
}

type PairwiseComparison struct {
	LeftKey           string  `json:"left_key"`
	RightKey          string  `json:"right_key"`
	SharedTracks      int     `json:"shared_tracks"`
	OverlapAtK        float64 `json:"overlap_at_k"`
	JaccardAtK        float64 `json:"jaccard_at_k"`
	SameTopGenre      bool    `json:"same_top_genre"`
	LeftPredicted     string  `json:"left_predicted"`
	RightPredicted    string  `json:"right_predicted"`
	Note              string  `json:"note,omitempty"`
}

type CompareMatrixResponse struct {
	TopK        int                     `json:"top_k"`
	Runs        map[string]SearchResult `json:"runs"`
	Comparisons []PairwiseComparison    `json:"comparisons"`
}

type DatasetStats struct {
	TotalTracks      int            `json:"total_tracks"`
	DSPDimensions    int            `json:"dsp_dimensions"`
	YAMNetDimensions int            `json:"yamnet_dimensions"`
	MainGenreCounts  map[string]int `json:"main_genre_counts"`
	UniqueSubGenres  int            `json:"unique_sub_genres"`
}

type Engine struct {
	mu   sync.RWMutex
	data *db.IndexData
}

func NewEngine(data *db.IndexData) *Engine {
	if data == nil {
		data = &db.IndexData{
			Tracks: []db.IndexedTrack{},
			ByID:   map[string]int{},
			Stats: db.FeatureStats{
				DSPMean:     make([]float32, db.DSPDim),
				DSPStd:      make([]float32, db.DSPDim),
				YAMNetMean:  make([]float32, db.YAMNetDim),
				MainGenreDF: map[string]int{},
				SubGenreDF:  map[string]int{},
			},
		}
	}
	return &Engine{data: data}
}

func (e *Engine) ReplaceData(data *db.IndexData) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.data = data
}

func (e *Engine) GetTrackByID(trackID string) (db.IndexedTrack, bool) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	idx, ok := e.data.ByID[trackID]
	if !ok || idx < 0 || idx >= len(e.data.Tracks) {
		return db.IndexedTrack{}, false
	}
	return e.data.Tracks[idx], true
}

func (e *Engine) ListSampleTracks(limit int, genre string, query string) ([]db.Track, int) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if limit <= 0 || limit > 120 {
		limit = 36
	}
	qLower := strings.ToLower(strings.TrimSpace(query))
	out := make([]db.Track, 0, limit)
	totalMatching := 0

	for _, it := range e.data.Tracks {
		if genre != "" {
			matchedGenre := false
			for _, g := range it.Track.MainGenres {
				if g == genre {
					matchedGenre = true
					break
				}
			}
			if !matchedGenre {
				continue
			}
		}
		if qLower != "" {
			matchedText := strings.Contains(strings.ToLower(it.Track.TrackName), qLower) ||
				strings.Contains(strings.ToLower(it.Track.ArtistNames), qLower) ||
				strings.Contains(strings.ToLower(it.Track.AlbumName), qLower)
			if !matchedText {
				for _, sg := range it.Track.SubGenres {
					if strings.Contains(strings.ToLower(sg), qLower) {
						matchedText = true
						break
					}
				}
			}
			if !matchedText {
				continue
			}
		}

		totalMatching++
		if len(out) < limit {
			out = append(out, it.Track)
		}
	}
	return out, totalMatching
}

func (e *Engine) Stats() DatasetStats {
	e.mu.RLock()
	defer e.mu.RUnlock()
	genreCounts := make(map[string]int)
	subSet := make(map[string]struct{})
	for _, it := range e.data.Tracks {
		for _, mg := range it.Track.MainGenres {
			genreCounts[mg]++
		}
		for _, sg := range it.Track.SubGenres {
			subSet[sg] = struct{}{}
		}
	}
	return DatasetStats{
		TotalTracks:      len(e.data.Tracks),
		DSPDimensions:    db.DSPDim,
		YAMNetDimensions: db.YAMNetDim,
		MainGenreCounts:  genreCounts,
		UniqueSubGenres:  len(subSet),
	}
}

func (e *Engine) StandardizeDSP(dspRaw []float32) ([]float32, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if len(dspRaw) != db.DSPDim {
		return nil, fmt.Errorf("expected %d DSP dims, got %d", db.DSPDim, len(dspRaw))
	}
	out := make([]float32, db.DSPDim)
	for i := 0; i < db.DSPDim; i++ {
		std := e.data.Stats.DSPStd[i]
		if std < 1e-6 {
			std = 1.0
		}
		out[i] = (dspRaw[i] - e.data.Stats.DSPMean[i]) / std
	}
	return out, nil
}

func (e *Engine) CenterYAMNet(yamRaw []float32) ([]float32, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if len(yamRaw) != db.YAMNetDim {
		return nil, fmt.Errorf("expected %d YAMNet dims, got %d", db.YAMNetDim, len(yamRaw))
	}
	centered, _ := db.CenterAndNormalizeYAMNet(yamRaw, e.data.Stats.YAMNetMean)
	return centered, nil
}

func dotProduct(a, b []float32) float64 {
	var sum float64
	for i := range a {
		sum += float64(a[i]) * float64(b[i])
	}
	return sum
}

func euclideanDistance(a, b []float32) float64 {
	var sum float64
	for i := range a {
		diff := float64(a[i]) - float64(b[i])
		sum += diff * diff
	}
	return math.Sqrt(sum)
}

func (e *Engine) Query(
	dspStandardized []float32,
	yamnetVec []float32,
	feature FeatureType,
	metric MetricType,
	topK int,
	excludeTrackID string,
) (SearchResult, error) {
	start := time.Now()
	e.mu.RLock()
	defer e.mu.RUnlock()

	if topK <= 0 {
		topK = 15
	}
	if topK > 50 {
		topK = 50
	}

	var qVec []float32
	switch feature {
	case FeatureDSP:
		if len(dspStandardized) != db.DSPDim {
			return SearchResult{}, fmt.Errorf("invalid DSP query vector length: %d", len(dspStandardized))
		}
		qVec = dspStandardized
	case FeatureYAMNet:
		if len(yamnetVec) != db.YAMNetDim {
			return SearchResult{}, fmt.Errorf("invalid YAMNet query vector length: %d", len(yamnetVec))
		}
		qVec = yamnetVec
	default:
		return SearchResult{}, fmt.Errorf("unsupported feature type: %s", feature)
	}

	if metric != MetricCosine && metric != MetricEuclidean {
		return SearchResult{}, fmt.Errorf("unsupported metric type: %s", metric)
	}

	qNorm := float64(db.L2Norm(qVec))
	if qNorm < 1e-9 {
		qNorm = 1.0
	}

	type scored struct {
		idx     int
		sim     float64
		rawDist float64
	}

	candidates := make([]scored, 0, len(e.data.Tracks))
	dimScale := math.Sqrt(float64(len(qVec)))

	for idx := range e.data.Tracks {
		it := &e.data.Tracks[idx]
		if excludeTrackID != "" && it.Track.TrackID == excludeTrackID {
			continue
		}

		var tVec []float32
		var tNorm float64
		if feature == FeatureDSP {
			tVec = it.DSPVec
			tNorm = float64(it.DSPNorm)
		} else {
			tVec = it.YAMNetVec
			tNorm = float64(it.YAMNetNorm)
		}
		if tNorm < 1e-9 {
			tNorm = 1.0
		}

		var sim, rawDist float64
		if metric == MetricCosine {
			cos := dotProduct(qVec, tVec) / (qNorm * tNorm)
			if cos > 1.0 {
				cos = 1.0
			} else if cos < -1.0 {
				cos = -1.0
			}
			sim = cos
			rawDist = 1.0 - cos
		} else {
			d := euclideanDistance(qVec, tVec)
			rawDist = d
			// Dimension-scaled reciprocal similarity in (0, 1] for intuitive comparison & k-NN voting
			sim = 1.0 / (1.0 + (d / dimScale))
		}

		candidates = append(candidates, scored{
			idx:     idx,
			sim:     sim,
			rawDist: rawDist,
		})
	}

	sort.Slice(candidates, func(i, j int) bool {
		if metric == MetricEuclidean {
			return candidates[i].rawDist < candidates[j].rawDist
		}
		return candidates[i].sim > candidates[j].sim
	})

	if len(candidates) > topK {
		candidates = candidates[:topK]
	}

	neighbors := make([]RankedNeighbor, len(candidates))
	mainWeights := make(map[string]float64)
	mainCounts := make(map[string]int)
	subWeights := make(map[string]float64)
	subCounts := make(map[string]int)

	for i, c := range candidates {
		tr := e.data.Tracks[c.idx].Track
		neighbors[i] = RankedNeighbor{
			Rank:            i + 1,
			Track:           tr,
			SimilarityScore: math.Round(c.sim*10000) / 10000,
			RawDistance:     math.Round(c.rawDist*10000) / 10000,
		}

		// Positive similarity weight with rank decay, split across multi-label count & prior-calibrated (IDF lift)
		posSim := math.Max(0.02, c.sim)
		baseW := (posSim * posSim) / (1.0 + 0.08*float64(i))

		if mLen := len(tr.MainGenres); mLen > 0 {
			perGenreW := baseW / math.Sqrt(float64(mLen))
			for _, mg := range tr.MainGenres {
				mainWeights[mg] += perGenreW * e.genrePriorLift(mg, true)
				mainCounts[mg]++
			}
		}
		if sLen := len(tr.SubGenres); sLen > 0 {
			perSubW := baseW / math.Sqrt(float64(sLen))
			for _, sg := range tr.SubGenres {
				subWeights[sg] += perSubW * e.genrePriorLift(sg, false)
				subCounts[sg]++
			}
		}
	}

	mainScores := normalizeGenreVotes(mainWeights, mainCounts, 8)
	subScores := normalizeGenreVotes(subWeights, subCounts, 10)
	predicted := "Unknown"
	if len(mainScores) > 0 {
		predicted = mainScores[0].Genre
	}

	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
	return SearchResult{
		Feature:        feature,
		Metric:         metric,
		TopK:           len(neighbors),
		QueryTimeMs:    math.Round(elapsedMs*100) / 100,
		PredictedGenre: predicted,
		MainGenres:     mainScores,
		SubGenres:      subScores,
		Neighbors:      neighbors,
	}, nil
}

func (e *Engine) genrePriorLift(genre string, isMain bool) float64 {
	total := len(e.data.Tracks)
	if total < 20 {
		return 1.0
	}
	var df int
	if isMain {
		df = e.data.Stats.MainGenreDF[genre]
		if df < 40 {
			df = 40
		}
		// Bayes prior-lift normalization (P(neighbors|G) ~ vote / P(G)^0.75) to correct 51% Pop chart skew
		return math.Pow(float64(total)/float64(df), 0.75)
	}
	df = e.data.Stats.SubGenreDF[genre]
	if df < 15 {
		df = 15
	}
	return math.Pow(float64(total)/float64(df), 0.40)
}

func normalizeGenreVotes(weights map[string]float64, counts map[string]int, maxItems int) []GenreScore {
	var total float64
	for _, w := range weights {
		total += w
	}
	if total <= 0 {
		return []GenreScore{}
	}
	out := make([]GenreScore, 0, len(weights))
	for g, w := range weights {
		out = append(out, GenreScore{
			Genre:         g,
			Confidence:    math.Round((w/total)*1000) / 1000,
			NeighborCount: counts[g],
		})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Confidence == out[j].Confidence {
			return out[i].NeighborCount > out[j].NeighborCount
		}
		return out[i].Confidence > out[j].Confidence
	})
	if len(out) > maxItems {
		out = out[:maxItems]
	}
	return out
}

func (e *Engine) CompareAll(
	dspStandardized []float32,
	yamnetVec []float32,
	topK int,
	excludeTrackID string,
) (CompareMatrixResponse, error) {
	combos := []struct {
		key     string
		feature FeatureType
		metric  MetricType
	}{
		{"dsp_cosine", FeatureDSP, MetricCosine},
		{"dsp_euclidean", FeatureDSP, MetricEuclidean},
		{"yamnet_cosine", FeatureYAMNet, MetricCosine},
		{"yamnet_euclidean", FeatureYAMNet, MetricEuclidean},
	}

	runs := make(map[string]SearchResult, len(combos))
	for _, c := range combos {
		res, err := e.Query(dspStandardized, yamnetVec, c.feature, c.metric, topK, excludeTrackID)
		if err != nil {
			return CompareMatrixResponse{}, err
		}
		runs[c.key] = res
	}

	pairs := []struct {
		left, right, note string
	}{
		{
			"dsp_cosine",
			"dsp_euclidean",
			"Same 68-D Z-score DSP features, comparing angle-only Cosine vs. magnitude-sensitive Euclidean L2.",
		},
		{
			"dsp_cosine",
			"yamnet_cosine",
			"Same Cosine similarity metric, comparing low-level signal processing (MFCC/Chroma/BPM) vs. 1024-D deep AudioSet embeddings.",
		},
		{
			"dsp_euclidean",
			"yamnet_euclidean",
			"Same Euclidean L2 metric across handcrafted DSP vs. deep YAMNet representation spaces.",
		},
		{
			"yamnet_cosine",
			"yamnet_euclidean",
			"On L2-normalized unit vectors (YAMNet), ||q - x||^2 = 2(1 - cos(q,x)), so rank orderings are mathematically equivalent.",
		},
	}

	comparisons := make([]PairwiseComparison, 0, len(pairs))
	for _, p := range pairs {
		lRun := runs[p.left]
		rRun := runs[p.right]
		comparisons = append(comparisons, computePairOverlap(p.left, p.right, lRun, rRun, p.note))
	}

	return CompareMatrixResponse{
		TopK:        topK,
		Runs:        runs,
		Comparisons: comparisons,
	}, nil
}

func computePairOverlap(leftKey, rightKey string, left, right SearchResult, note string) PairwiseComparison {
	lSet := make(map[string]struct{}, len(left.Neighbors))
	unionSet := make(map[string]struct{}, len(left.Neighbors)+len(right.Neighbors))
	for _, n := range left.Neighbors {
		lSet[n.Track.TrackID] = struct{}{}
		unionSet[n.Track.TrackID] = struct{}{}
	}
	shared := 0
	for _, n := range right.Neighbors {
		unionSet[n.Track.TrackID] = struct{}{}
		if _, ok := lSet[n.Track.TrackID]; ok {
			shared++
		}
	}

	denom := math.Max(1, float64(math.Min(float64(len(left.Neighbors)), float64(len(right.Neighbors)))))
	overlap := float64(shared) / denom
	jaccard := 0.0
	if len(unionSet) > 0 {
		jaccard = float64(shared) / float64(len(unionSet))
	}

	return PairwiseComparison{
		LeftKey:        leftKey,
		RightKey:       rightKey,
		SharedTracks:   shared,
		OverlapAtK:     math.Round(overlap*1000) / 1000,
		JaccardAtK:     math.Round(jaccard*1000) / 1000,
		SameTopGenre:   left.PredictedGenre == right.PredictedGenre,
		LeftPredicted:  left.PredictedGenre,
		RightPredicted: right.PredictedGenre,
		Note:           note,
	}
}
