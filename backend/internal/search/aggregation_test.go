package search

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"rectune/backend/internal/db"
)

func TestMiddlewareAggregationAlgorithms(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const numTracks = 300

	tracks := make([]db.IndexedTrack, numTracks)
	byID := make(map[string]int, numTracks)

	for i := 0; i < numTracks; i++ {
		dsp := make([]float32, db.DSPDim)
		for d := range dsp {
			dsp[d] = float32(rng.NormFloat64())
		}
		yam := make([]float32, db.YAMNetDim)
		for d := range yam {
			yam[d] = float32(rng.NormFloat64())
		}
		yamNorm := db.L2Norm(yam)
		for d := range yam {
			yam[d] /= yamNorm
		}

		id := fmt.Sprintf("track_%03d", i)
		genres := []string{"Rock"}
		if i%3 == 0 {
			genres = []string{"Hip Hop", "R&B"}
		} else if i%2 == 0 {
			genres = []string{"Pop"}
		}
		tracks[i] = db.IndexedTrack{
			Track: db.Track{
				TrackID:    id,
				TrackName:  fmt.Sprintf("Song %d", i),
				MainGenres: genres,
				SubGenres:  []string{"trap soul"},
			},
			DSPVec:      dsp,
			DSPNorm:     db.L2Norm(dsp),
			YAMNetVec:   yam,
			YAMNetNorm:  1.0,
			TimbreNorm:  db.L2Norm(dsp[:40]),
			HarmonyNorm: db.L2Norm(dsp[40:59]),
			RhythmNorm:  db.L2Norm(dsp[59:68]),
		}
		byID[id] = i
	}

	eng := NewEngine(&db.IndexData{
		Tracks: tracks,
		ByID:   byID,
		Stats: db.FeatureStats{
			DSPMean:     make([]float32, db.DSPDim),
			DSPStd:      makeVec(db.DSPDim, 1.0, -1, 0),
			YAMNetMean:  make([]float32, db.YAMNetDim),
			MainGenreDF: map[string]int{"Rock": 100, "Pop": 100, "Hip Hop": 100, "R&B": 100},
			SubGenreDF:  map[string]int{"trap soul": 300},
		},
	})

	qDSP := tracks[0].DSPVec
	qYam := tracks[0].YAMNetVec
	comp, err := eng.CompareAggregations(qDSP, qYam, DefaultStreamWeights(), 10, "track_000")
	if err != nil {
		t.Fatalf("CompareAggregations failed: %v", err)
	}

	naive := comp.Runs["naive"]
	ta := comp.Runs["ta"]
	fa := comp.Runs["fa"]
	nra := comp.Runs["nra"]

	// 1. TA and FA must match Naive Top-K 100% in both IDs and exact scores
	if ta.Telemetry.ExactTopKSetAgreement != 1.0 {
		t.Fatalf("TA failed exact Top-K optimality: agreement=%v", ta.Telemetry.ExactTopKSetAgreement)
	}
	if fa.Telemetry.ExactTopKSetAgreement != 1.0 {
		t.Fatalf("FA failed exact Top-K optimality: agreement=%v", fa.Telemetry.ExactTopKSetAgreement)
	}
	for i := 0; i < 10; i++ {
		if ta.Neighbors[i].Track.TrackID != naive.Neighbors[i].Track.TrackID {
			t.Fatalf("TA rank %d mismatch: %s vs %s", i+1, ta.Neighbors[i].Track.TrackID, naive.Neighbors[i].Track.TrackID)
		}
		if fa.Neighbors[i].Track.TrackID != naive.Neighbors[i].Track.TrackID {
			t.Fatalf("FA rank %d mismatch: %s vs %s", i+1, fa.Neighbors[i].Track.TrackID, naive.Neighbors[i].Track.TrackID)
		}
	}

	// 2. Fagin-Lotem-Naor theorem: TA scans no deeper than FA (TA.DepthScanned <= FA.DepthScanned)
	if ta.Telemetry.DepthScanned > fa.Telemetry.DepthScanned {
		t.Fatalf("expected TA depth (%d) <= FA depth (%d)", ta.Telemetry.DepthScanned, fa.Telemetry.DepthScanned)
	}
	if ta.Telemetry.DepthScanned >= naive.Telemetry.DepthScanned {
		t.Fatalf("expected TA early stopping (%d < %d)", ta.Telemetry.DepthScanned, naive.Telemetry.DepthScanned)
	}

	// 3. NRA must use strictly 0 random accesses, match exact Top-K set 100%, and satisfy W(d) <= trueScore <= B(d)
	if nra.Telemetry.RandomAccesses != 0 {
		t.Fatalf("NRA must perform 0 random accesses, got %d", nra.Telemetry.RandomAccesses)
	}
	if nra.Telemetry.ExactTopKSetAgreement != 1.0 {
		t.Fatalf("NRA failed exact Top-K set optimality: agreement=%v", nra.Telemetry.ExactTopKSetAgreement)
	}

	trueScores := make(map[string]float64, 10)
	for _, n := range naive.Neighbors {
		trueScores[n.Track.TrackID] = n.AggregateScore
	}
	for _, n := range nra.Neighbors {
		exact := trueScores[n.Track.TrackID]
		if n.LowerBound > exact+1e-3 || n.UpperBound < exact-1e-3 {
			t.Fatalf("NRA bounds [%v, %v] did not bracket exact score %v for %s",
				n.LowerBound, n.UpperBound, exact, n.Track.TrackID)
		}
		if math.IsNaN(n.LowerBound) || math.IsNaN(n.UpperBound) {
			t.Fatalf("NaN bound in NRA output")
		}
	}
}
