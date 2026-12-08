package search

import (
	"fmt"
	"math"
	"sort"
	"time"

	"rectune/backend/internal/db"
)

type AggregationAlgo string

const (
	AlgoTA    AggregationAlgo = "ta"    // Threshold Algorithm (sorted + random access, early threshold stop)
	AlgoFA    AggregationAlgo = "fa"    // Fagin's Algorithm (sorted until K seen in all lists, then random access)
	AlgoNRA   AggregationAlgo = "nra"   // No-Random-Access Algorithm (sorted access only, [W(d), B(d)] bound stop)
	AlgoNaive AggregationAlgo = "naive" // Full exhaustive linear scan baseline
)

type StreamWeights struct {
	YAMNet  float64 `json:"yamnet"`  // Deep AudioSet 1024-D (mean-centered)
	Timbre  float64 `json:"timbre"`  // 20 MFCC mean + std (40-D)
	Harmony float64 `json:"harmony"` // 12 Chroma + 7 Spectral Contrast (19-D)
	Rhythm  float64 `json:"rhythm"`  // Spectral Centroid/Bandwidth/Rolloff/ZCR + Tempo (9-D)
}

func DefaultStreamWeights() StreamWeights {
	return StreamWeights{
		YAMNet:  0.45,
		Timbre:  0.25,
		Harmony: 0.15,
		Rhythm:  0.15,
	}
}

func (w StreamWeights) Normalized() ([4]float64, error) {
	raw := [4]float64{w.YAMNet, w.Timbre, w.Harmony, w.Rhythm}
	var sum float64
	for _, v := range raw {
		if v < 0 {
			return raw, fmt.Errorf("aggregation weights must be non-negative (monotone requirement)")
		}
		sum += v
	}
	if sum <= 1e-9 {
		def := DefaultStreamWeights()
		return [4]float64{def.YAMNet, def.Timbre, def.Harmony, def.Rhythm}, nil
	}
	for i := range raw {
		raw[i] /= sum
	}
	return raw, nil
}

type StreamBreakdown struct {
	YAMNet  *float64 `json:"yamnet,omitempty"`
	Timbre  *float64 `json:"timbre,omitempty"`
	Harmony *float64 `json:"harmony,omitempty"`
	Rhythm  *float64 `json:"rhythm,omitempty"`
}

type AggregatedNeighbor struct {
	Rank           int             `json:"rank"`
	Track          db.Track        `json:"track"`
	AggregateScore float64         `json:"aggregate_score"` // Exact score for TA/FA/Naive; Lower bound W(d) for NRA
	LowerBound     float64         `json:"lower_bound"`     // W(d)
	UpperBound     float64         `json:"upper_bound"`     // B(d) (equals AggregateScore for TA/FA/Naive)
	StreamsSeen    int             `json:"streams_seen"`    // Number of sorted streams where object appeared
	StreamScores   StreamBreakdown `json:"stream_scores"`
}

type MiddlewareTelemetry struct {
	Algorithm             AggregationAlgo `json:"algorithm"`
	TotalObjects          int             `json:"total_objects"`
	ActiveStreams         int             `json:"active_streams"`
	DepthScanned          int             `json:"depth_scanned"`
	DepthPrunedPct        float64         `json:"depth_pruned_pct"`
	UniqueCandidatesSeen  int             `json:"unique_candidates_seen"`
	SortedAccesses        int             `json:"sorted_accesses"`
	RandomAccesses        int             `json:"random_accesses"`
	TotalAccesses         int             `json:"total_accesses"`
	StoppingThreshold     float64         `json:"stopping_threshold"`
	ExecutionTimeMs       float64         `json:"execution_time_ms"`
	ExactTopKSetAgreement float64         `json:"exact_top_k_set_agreement"`
}

type AggregationRunResult struct {
	Algorithm      AggregationAlgo      `json:"algorithm"`
	TopK           int                  `json:"top_k"`
	Weights        StreamWeights        `json:"weights"`
	PredictedGenre string               `json:"predicted_genre"`
	MainGenres     []GenreScore         `json:"main_genres"`
	SubGenres      []GenreScore         `json:"sub_genres"`
	Telemetry      MiddlewareTelemetry  `json:"telemetry"`
	Neighbors      []AggregatedNeighbor `json:"neighbors"`
}

type AggregateCompareResponse struct {
	TopK    int                             `json:"top_k"`
	Weights StreamWeights                   `json:"weights"`
	Runs    map[string]AggregationRunResult `json:"runs"` // "ta", "fa", "nra", "naive"
}

type posting struct {
	docIdx int
	score  float64
}

type streamIndex struct {
	streamID int
	weight   float64
	sorted   []posting // Descending by score in [0, 1]
	random   []float64 // Indexed by docIdx (0..N-1)
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}

func normalizedCosine01(a, b []float32, aNorm, bNorm float64) float64 {
	if aNorm < 1e-9 || bNorm < 1e-9 {
		return 0.5
	}
	cos := dotProduct(a, b) / (aNorm * bNorm)
	if cos > 1.0 {
		cos = 1.0
	} else if cos < -1.0 {
		cos = -1.0
	}
	// Map [-1, 1] monotonically into [0, 1] so NRA unseen lower bound is cleanly 0.0
	return 0.5 * (cos + 1.0)
}

func (e *Engine) buildSortedStreams(
	dspStd []float32,
	yamnetCentered []float32,
	weights [4]float64,
	excludeTrackID string,
) ([]streamIndex, []int, error) {
	if len(dspStd) != db.DSPDim {
		return nil, nil, fmt.Errorf("invalid DSP vector length: %d", len(dspStd))
	}
	if len(yamnetCentered) != db.YAMNetDim {
		return nil, nil, fmt.Errorf("invalid YAMNet vector length: %d", len(yamnetCentered))
	}

	// Map docIdx (0..validN-1) -> index in e.data.Tracks
	docToTrack := make([]int, 0, len(e.data.Tracks))
	for idx := range e.data.Tracks {
		if excludeTrackID != "" && e.data.Tracks[idx].Track.TrackID == excludeTrackID {
			continue
		}
		docToTrack = append(docToTrack, idx)
	}
	validN := len(docToTrack)

	qYamNorm := float64(db.L2Norm(yamnetCentered))
	qTimbre := dspStd[:40]
	qTimbreNorm := float64(db.L2Norm(qTimbre))
	qHarmony := dspStd[40:59]
	qHarmonyNorm := float64(db.L2Norm(qHarmony))
	qRhythm := dspStd[59:68]
	qRhythmNorm := float64(db.L2Norm(qRhythm))

	var streams []streamIndex
	for sID := 0; sID < 4; sID++ {
		if weights[sID] <= 1e-9 {
			continue
		}
		ra := make([]float64, validN)
		sortedList := make([]posting, validN)

		for docIdx, trackIdx := range docToTrack {
			it := &e.data.Tracks[trackIdx]
			var sc float64
			switch sID {
			case 0:
				sc = normalizedCosine01(yamnetCentered, it.YAMNetVec, qYamNorm, float64(it.YAMNetNorm))
			case 1:
				sc = normalizedCosine01(qTimbre, it.DSPVec[:40], qTimbreNorm, float64(it.TimbreNorm))
			case 2:
				sc = normalizedCosine01(qHarmony, it.DSPVec[40:59], qHarmonyNorm, float64(it.HarmonyNorm))
			case 3:
				sc = normalizedCosine01(qRhythm, it.DSPVec[59:68], qRhythmNorm, float64(it.RhythmNorm))
			}
			ra[docIdx] = sc
			sortedList[docIdx] = posting{docIdx: docIdx, score: sc}
		}

		sort.Slice(sortedList, func(i, j int) bool {
			if sortedList[i].score == sortedList[j].score {
				return sortedList[i].docIdx < sortedList[j].docIdx
			}
			return sortedList[i].score > sortedList[j].score
		})

		streams = append(streams, streamIndex{
			streamID: sID,
			weight:   weights[sID],
			sorted:   sortedList,
			random:   ra,
		})
	}
	return streams, docToTrack, nil
}

// RunAggregation executes a single middleware Top-K algorithm (TA, FA, NRA, or Naive).
func (e *Engine) RunAggregation(
	dspStd []float32,
	yamnetCentered []float32,
	algo AggregationAlgo,
	weights StreamWeights,
	topK int,
	excludeTrackID string,
) (AggregationRunResult, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()

	if topK <= 0 {
		topK = 12
	}
	if topK > 50 {
		topK = 50
	}

	normW, err := weights.Normalized()
	if err != nil {
		return AggregationRunResult{}, err
	}
	normalizedWeights := StreamWeights{
		YAMNet:  round4(normW[0]),
		Timbre:  round4(normW[1]),
		Harmony: round4(normW[2]),
		Rhythm:  round4(normW[3]),
	}

	streams, docToTrack, err := e.buildSortedStreams(dspStd, yamnetCentered, normW, excludeTrackID)
	if err != nil {
		return AggregationRunResult{}, err
	}

	res, err := e.executeAlgoOnStreams(streams, docToTrack, algo, normalizedWeights, topK)
	if err != nil {
		return AggregationRunResult{}, err
	}

	// Verify exact Top-K set agreement against ground-truth Naive scan
	if algo != AlgoNaive {
		exact, err := e.executeAlgoOnStreams(streams, docToTrack, AlgoNaive, normalizedWeights, topK)
		if err == nil {
			res.Telemetry.ExactTopKSetAgreement = computeTopKAgreement(res.Neighbors, exact.Neighbors)
		}
	} else {
		res.Telemetry.ExactTopKSetAgreement = 1.0
	}

	return res, nil
}

// CompareAggregations executes TA, FA, NRA, and Naive side-by-side over the identical 4 sorted streams.
func (e *Engine) CompareAggregations(
	dspStd []float32,
	yamnetCentered []float32,
	weights StreamWeights,
	topK int,
	excludeTrackID string,
) (AggregateCompareResponse, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()

	if topK <= 0 {
		topK = 12
	}
	if topK > 50 {
		topK = 50
	}

	normW, err := weights.Normalized()
	if err != nil {
		return AggregateCompareResponse{}, err
	}
	normalizedWeights := StreamWeights{
		YAMNet:  round4(normW[0]),
		Timbre:  round4(normW[1]),
		Harmony: round4(normW[2]),
		Rhythm:  round4(normW[3]),
	}

	streams, docToTrack, err := e.buildSortedStreams(dspStd, yamnetCentered, normW, excludeTrackID)
	if err != nil {
		return AggregateCompareResponse{}, err
	}

	naiveRes, err := e.executeAlgoOnStreams(streams, docToTrack, AlgoNaive, normalizedWeights, topK)
	if err != nil {
		return AggregateCompareResponse{}, err
	}
	naiveRes.Telemetry.ExactTopKSetAgreement = 1.0

	runs := map[string]AggregationRunResult{
		string(AlgoNaive): naiveRes,
	}

	for _, algo := range []AggregationAlgo{AlgoTA, AlgoFA, AlgoNRA} {
		r, err := e.executeAlgoOnStreams(streams, docToTrack, algo, normalizedWeights, topK)
		if err != nil {
			return AggregateCompareResponse{}, err
		}
		r.Telemetry.ExactTopKSetAgreement = computeTopKAgreement(r.Neighbors, naiveRes.Neighbors)
		runs[string(algo)] = r
	}

	return AggregateCompareResponse{
		TopK:    topK,
		Weights: normalizedWeights,
		Runs:    runs,
	}, nil
}

func computeTopKAgreement(a, b []AggregatedNeighbor) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 1.0
	}
	setB := make(map[string]struct{}, len(b))
	for _, n := range b {
		setB[n.Track.TrackID] = struct{}{}
	}
	shared := 0
	for _, n := range a {
		if _, ok := setB[n.Track.TrackID]; ok {
			shared++
		}
	}
	return math.Round((float64(shared)/float64(len(b)))*1000) / 1000
}

type aggCandidate struct {
	docIdx      int
	lower       float64
	upper       float64
	seenMask    uint8
	streamVals  [4]float64
	streamKnown [4]bool
}

func (e *Engine) executeAlgoOnStreams(
	streams []streamIndex,
	docToTrack []int,
	algo AggregationAlgo,
	weights StreamWeights,
	topK int,
) (AggregationRunResult, error) {
	start := time.Now()
	validN := len(docToTrack)
	m := len(streams)
	if validN == 0 || m == 0 {
		return AggregationRunResult{
			Algorithm: algo,
			TopK:      0,
			Weights:   weights,
			Neighbors: []AggregatedNeighbor{},
		}, nil
	}
	if topK > validN {
		topK = validN
	}

	var (
		sortedAccesses int
		randomAccesses int
		depthScanned   int
		uniqueSeen     int
		tau            float64
		selected       []aggCandidate
	)

	switch algo {
	case AlgoNaive:
		depthScanned = validN
		uniqueSeen = validN
		cands := make([]aggCandidate, validN)
		for docIdx := 0; docIdx < validN; docIdx++ {
			c := aggCandidate{docIdx: docIdx}
			for j, st := range streams {
				sortedAccesses++
				sc := st.random[docIdx]
				c.lower += st.weight * sc
				c.seenMask |= (1 << j)
				c.streamVals[st.streamID] = sc
				c.streamKnown[st.streamID] = true
			}
			c.upper = c.lower
			cands[docIdx] = c
		}
		sort.Slice(cands, func(i, j int) bool {
			if cands[i].lower == cands[j].lower {
				return cands[i].docIdx < cands[j].docIdx
			}
			return cands[i].lower > cands[j].lower
		})
		selected = cands[:topK]

	case AlgoTA:
		// Threshold Algorithm (Fagin, Lotem & Naor, PODS 2001)
		evaluated := make([]bool, validN)
		highWater := make([]float64, m)
		topBuf := make([]aggCandidate, 0, topK+1)

		for depth := 0; depth < validN; depth++ {
			depthScanned = depth + 1
			for j := 0; j < m; j++ {
				p := streams[j].sorted[depth]
				sortedAccesses++
				highWater[j] = p.score

				if !evaluated[p.docIdx] {
					evaluated[p.docIdx] = true
					uniqueSeen++

					c := aggCandidate{
						docIdx:   p.docIdx,
						seenMask: (1 << m) - 1,
					}
					for o := 0; o < m; o++ {
						var sc float64
						if o == j {
							sc = p.score
						} else {
							randomAccesses++
							sc = streams[o].random[p.docIdx]
						}
						c.lower += streams[o].weight * sc
						c.streamVals[streams[o].streamID] = sc
						c.streamKnown[streams[o].streamID] = true
					}
					c.upper = c.lower
					topBuf = insertTopKCandidate(topBuf, c, topK)
				}
			}

			tau = 0
			for j := 0; j < m; j++ {
				tau += streams[j].weight * highWater[j]
			}

			// Halting Rule: Top-K buffer is full AND K-th highest score >= threshold tau
			if len(topBuf) >= topK && topBuf[topK-1].lower >= tau-1e-12 {
				break
			}
		}
		selected = topBuf

	case AlgoFA:
		// Fagin's Algorithm (Fagin, PODS 1996)
		allMask := uint8((1 << m) - 1)
		seenMask := make([]uint8, validN)
		knownScores := make([][4]float64, validN)
		seenDocs := make([]int, 0, topK*m*2)
		fullMatches := 0
		highWater := make([]float64, m)

		// Phase 1: Sorted access in lockstep until K objects appear in ALL m lists
		for depth := 0; depth < validN; depth++ {
			depthScanned = depth + 1
			for j := 0; j < m; j++ {
				p := streams[j].sorted[depth]
				sortedAccesses++
				highWater[j] = p.score

				prev := seenMask[p.docIdx]
				if prev == 0 {
					seenDocs = append(seenDocs, p.docIdx)
				}
				knownScores[p.docIdx][j] = p.score
				next := prev | (1 << j)
				seenMask[p.docIdx] = next
				if prev != allMask && next == allMask {
					fullMatches++
				}
			}

			tau = 0
			for j := 0; j < m; j++ {
				tau += streams[j].weight * highWater[j]
			}
			if fullMatches >= topK {
				break
			}
		}

		// Phase 2: Random access ONLY for missing stream attributes of seen candidates
		uniqueSeen = len(seenDocs)
		topBuf := make([]aggCandidate, 0, topK+1)
		for _, docIdx := range seenDocs {
			mask := seenMask[docIdx]
			c := aggCandidate{
				docIdx:   docIdx,
				seenMask: mask,
			}
			for j := 0; j < m; j++ {
				var sc float64
				if (mask & (1 << j)) != 0 {
					sc = knownScores[docIdx][j]
				} else {
					randomAccesses++
					sc = streams[j].random[docIdx]
				}
				c.lower += streams[j].weight * sc
				c.streamVals[streams[j].streamID] = sc
				c.streamKnown[streams[j].streamID] = true
			}
			c.upper = c.lower
			topBuf = insertTopKCandidate(topBuf, c, topK)
		}
		selected = topBuf

	case AlgoNRA:
		// No-Random-Access Algorithm (Fagin, Lotem & Naor, PODS 2001)
		// Strictly 0 random accesses: maintains [W(d), B(d)] score bounds using O(1) bitmask frontier table.
		posInS := make([]int, validN)
		for i := range posInS {
			posInS[i] = -1
		}
		cands := make([]aggCandidate, 0, topK*m*4)
		highWater := make([]float64, m)
		numMasks := 1 << m
		missingUpper := make([]float64, numMasks)
		topIdx := make([]int, 0, topK+1)

		candBetter := func(aIdx, bIdx int) bool {
			ca, cb := &cands[aIdx], &cands[bIdx]
			if math.Abs(ca.lower-cb.lower) > 1e-12 {
				return ca.lower > cb.lower
			}
			if math.Abs(ca.upper-cb.upper) > 1e-12 {
				return ca.upper > cb.upper
			}
			return ca.docIdx < cb.docIdx
		}

		for depth := 0; depth < validN; depth++ {
			depthScanned = depth + 1
			for j := 0; j < m; j++ {
				p := streams[j].sorted[depth]
				sortedAccesses++
				highWater[j] = p.score

				idxInS := posInS[p.docIdx]
				if idxInS == -1 {
					idxInS = len(cands)
					posInS[p.docIdx] = idxInS
					cands = append(cands, aggCandidate{docIdx: p.docIdx})
				}
				bit := uint8(1 << j)
				if (cands[idxInS].seenMask & bit) == 0 {
					cands[idxInS].seenMask |= bit
					cands[idxInS].lower += streams[j].weight * p.score
					sID := streams[j].streamID
					cands[idxInS].streamVals[sID] = p.score
					cands[idxInS].streamKnown[sID] = true
				}
			}

			// Precompute upper-bound slack for all 2^m bitmasks (at most 16 masks!)
			for mask := 0; mask < numMasks; mask++ {
				var rem float64
				for j := 0; j < m; j++ {
					if (mask & (1 << j)) == 0 {
						rem += streams[j].weight * highWater[j]
					}
				}
				missingUpper[mask] = rem
			}
			tau = missingUpper[0]

			if len(cands) < topK {
				continue
			}

			// Single O(|S|) pass without mutating cands order: find Top-K by W(d) and max B(d) outside Top-K
			topIdx = topIdx[:0]
			maxOutsideUpper := 0.0
			if len(cands) < validN {
				maxOutsideUpper = tau
			}

			for i := range cands {
				cands[i].upper = cands[i].lower + missingUpper[cands[i].seenMask]
				if len(topIdx) == topK && !candBetter(i, topIdx[topK-1]) {
					if cands[i].upper > maxOutsideUpper {
						maxOutsideUpper = cands[i].upper
					}
					continue
				}
				// Insert index i into small sorted topIdx (K <= 50)
				pos := len(topIdx)
				for pos > 0 && candBetter(i, topIdx[pos-1]) {
					pos--
				}
				if len(topIdx) == topK {
					evicted := topIdx[topK-1]
					if cands[evicted].upper > maxOutsideUpper {
						maxOutsideUpper = cands[evicted].upper
					}
					copy(topIdx[pos+1:], topIdx[pos:topK-1])
					topIdx[pos] = i
				} else {
					topIdx = append(topIdx, 0)
					copy(topIdx[pos+1:], topIdx[pos:len(topIdx)-1])
					topIdx[pos] = i
				}
			}

			kthLower := cands[topIdx[topK-1]].lower
			// Halting Rule: min_{d in T_K} W(d) >= max_{x not in T_K} B(x)
			if kthLower >= maxOutsideUpper-1e-12 {
				break
			}
		}

		uniqueSeen = len(cands)
		selected = make([]aggCandidate, len(topIdx))
		for i, cIdx := range topIdx {
			selected[i] = cands[cIdx]
		}

	default:
		return AggregationRunResult{}, fmt.Errorf("unsupported aggregation algorithm: %s", algo)
	}

	// Build neighbors & weighted prior-calibrated genre votes
	neighbors := make([]AggregatedNeighbor, len(selected))
	mainWeights := make(map[string]float64)
	mainCounts := make(map[string]int)
	subWeights := make(map[string]float64)
	subCounts := make(map[string]int)

	for i, c := range selected {
		tr := e.data.Tracks[docToTrack[c.docIdx]].Track
		streamsSeen := bitsCount8(c.seenMask)

		var sb StreamBreakdown
		if c.streamKnown[0] {
			v := round4(c.streamVals[0])
			sb.YAMNet = &v
		}
		if c.streamKnown[1] {
			v := round4(c.streamVals[1])
			sb.Timbre = &v
		}
		if c.streamKnown[2] {
			v := round4(c.streamVals[2])
			sb.Harmony = &v
		}
		if c.streamKnown[3] {
			v := round4(c.streamVals[3])
			sb.Rhythm = &v
		}

		neighbors[i] = AggregatedNeighbor{
			Rank:           i + 1,
			Track:          tr,
			AggregateScore: round4(c.lower),
			LowerBound:     round4(c.lower),
			UpperBound:     round4(c.upper),
			StreamsSeen:    streamsSeen,
			StreamScores:   sb,
		}

		posSim := math.Max(0.02, c.lower)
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

	prunedPct := 0.0
	if validN > 0 {
		prunedPct = math.Round((1.0-float64(depthScanned)/float64(validN))*10000) / 100
		if prunedPct < 0 {
			prunedPct = 0
		}
	}

	elapsedMs := float64(time.Since(start).Microseconds()) / 1000.0
	return AggregationRunResult{
		Algorithm:      algo,
		TopK:           len(neighbors),
		Weights:        weights,
		PredictedGenre: predicted,
		MainGenres:     mainScores,
		SubGenres:      subScores,
		Telemetry: MiddlewareTelemetry{
			Algorithm:            algo,
			TotalObjects:         validN,
			ActiveStreams:        m,
			DepthScanned:         depthScanned,
			DepthPrunedPct:       prunedPct,
			UniqueCandidatesSeen: uniqueSeen,
			SortedAccesses:       sortedAccesses,
			RandomAccesses:       randomAccesses,
			TotalAccesses:        sortedAccesses + randomAccesses,
			StoppingThreshold:    round4(tau),
			ExecutionTimeMs:      math.Round(elapsedMs*100) / 100,
		},
		Neighbors: neighbors,
	}, nil
}

func insertTopKCandidate(buf []aggCandidate, c aggCandidate, k int) []aggCandidate {
	if len(buf) == k && c.lower <= buf[k-1].lower {
		return buf
	}
	pos := sort.Search(len(buf), func(i int) bool {
		if buf[i].lower == c.lower {
			return buf[i].docIdx > c.docIdx
		}
		return buf[i].lower < c.lower
	})
	buf = append(buf, aggCandidate{})
	copy(buf[pos+1:], buf[pos:])
	buf[pos] = c
	if len(buf) > k {
		buf = buf[:k]
	}
	return buf
}

func bitsCount8(x uint8) int {
	cnt := 0
	for x != 0 {
		cnt += int(x & 1)
		x >>= 1
	}
	return cnt
}
