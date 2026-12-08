package search

import (
	"math"
	"testing"

	"rectune/backend/internal/db"
)

func makeVec(dim int, fill float32, idx int, val float32) []float32 {
	v := make([]float32, dim)
	for i := range v {
		v[i] = fill
	}
	if idx >= 0 && idx < dim {
		v[idx] = val
	}
	return v
}

func TestEngineQueryAndCompare(t *testing.T) {
	t1DSP := makeVec(db.DSPDim, 0, 0, 1.0)
	t2DSP := makeVec(db.DSPDim, 0, 0, 5.0) // Same direction as t1, larger magnitude!
	t3DSP := makeVec(db.DSPDim, 0, 1, 1.0) // Orthogonal direction

	t1Yam := makeVec(db.YAMNetDim, 0, 0, 1.0)
	t2Yam := makeVec(db.YAMNetDim, 0, 1, 1.0)
	t3Yam := makeVec(db.YAMNetDim, 0, 0, 0.8)
	t3Yam[1] = 0.6

	stats := db.FeatureStats{
		DSPMean: make([]float32, db.DSPDim),
		DSPStd:  makeVec(db.DSPDim, 1.0, -1, 0),
	}

	data := &db.IndexData{
		Tracks: []db.IndexedTrack{
			{
				Track: db.Track{
					TrackID:    "t1",
					TrackName:  "Rock Song A",
					MainGenres: []string{"Rock"},
					SubGenres:  []string{"indie rock"},
				},
				DSPVec:     t1DSP,
				DSPNorm:    db.L2Norm(t1DSP),
				YAMNetVec:  t1Yam,
				YAMNetNorm: db.L2Norm(t1Yam),
			},
			{
				Track: db.Track{
					TrackID:    "t2",
					TrackName:  "Rock Song B (Loud)",
					MainGenres: []string{"Rock"},
					SubGenres:  []string{"hard rock"},
				},
				DSPVec:     t2DSP,
				DSPNorm:    db.L2Norm(t2DSP),
				YAMNetVec:  t2Yam,
				YAMNetNorm: db.L2Norm(t2Yam),
			},
			{
				Track: db.Track{
					TrackID:    "t3",
					TrackName:  "Jazz Song C",
					MainGenres: []string{"Jazz"},
					SubGenres:  []string{"cool jazz"},
				},
				DSPVec:     t3DSP,
				DSPNorm:    db.L2Norm(t3DSP),
				YAMNetVec:  t3Yam,
				YAMNetNorm: db.L2Norm(t3Yam),
			},
		},
		ByID: map[string]int{"t1": 0, "t2": 1, "t3": 2},
		Stats: stats,
	}

	eng := NewEngine(data)

	// Query near [0.9, 0.1, 0, ...] in DSP space:
	// Cosine should rank both t1 and t2 ahead of t3 (since t1 and t2 share exact angle [1,0,...]),
	// whereas Euclidean L2 penalizes t2's large magnitude (||[0.9,0.1] - [5,0]||_2 = 4.10 > ||[0.9,0.1] - [0,1]||_2 = 1.27)!
	qDSP := makeVec(db.DSPDim, 0, 0, 0.9)
	qDSP[1] = 0.1
	qYam := makeVec(db.YAMNetDim, 0, 0, 1.0)

	cosRes, err := eng.Query(qDSP, qYam, FeatureDSP, MetricCosine, 3, "")
	if err != nil {
		t.Fatalf("cosine query failed: %v", err)
	}
	if cosRes.PredictedGenre != "Rock" {
		t.Fatalf("expected predicted genre Rock, got %s", cosRes.PredictedGenre)
	}
	if cosRes.Neighbors[2].Track.TrackID != "t3" {
		t.Fatalf("expected t3 last under Cosine, got %s", cosRes.Neighbors[2].Track.TrackID)
	}

	eucRes, err := eng.Query(qDSP, qYam, FeatureDSP, MetricEuclidean, 3, "")
	if err != nil {
		t.Fatalf("euclidean query failed: %v", err)
	}
	if eucRes.Neighbors[0].Track.TrackID != "t1" || eucRes.Neighbors[1].Track.TrackID != "t3" {
		t.Fatalf("expected Euclidean order [t1, t3, t2], got [%s, %s, %s]",
			eucRes.Neighbors[0].Track.TrackID,
			eucRes.Neighbors[1].Track.TrackID,
			eucRes.Neighbors[2].Track.TrackID,
		)
	}

	comp, err := eng.CompareAll(qDSP, qYam, 2, "")
	if err != nil {
		t.Fatalf("CompareAll failed: %v", err)
	}
	if len(comp.Runs) != 4 || len(comp.Comparisons) != 4 {
		t.Fatalf("expected 4 runs and 4 pairwise comparisons, got %d and %d", len(comp.Runs), len(comp.Comparisons))
	}
	// Check DSP Cosine top-2 ({t1, t2}) vs DSP Euclidean top-2 ({t1, t3}) -> 1 shared track -> Overlap@2 = 0.5
	if math.Abs(comp.Comparisons[0].OverlapAtK-0.5) > 1e-6 {
		t.Fatalf("expected Overlap@2 = 0.5, got %v", comp.Comparisons[0].OverlapAtK)
	}
}
