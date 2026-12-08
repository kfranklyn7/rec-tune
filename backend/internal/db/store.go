package db

import (
	"database/sql"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"

	_ "modernc.org/sqlite"
)

const (
	DSPDim     = 68
	YAMNetDim  = 1024
	TimbreDim  = 40 // DSP[0:40]  - 20 MFCC means + 20 MFCC stds
	HarmonyDim = 19 // DSP[40:59] - 12 Chroma + 7 Spectral Contrast
	RhythmDim  = 9  // DSP[59:68] - Centroid/Bandwidth/Rolloff/ZCR + Tempo BPM
)

type Track struct {
	TrackID          string   `json:"track_id"`
	Rank             *int     `json:"rank,omitempty"`
	TrackName        string   `json:"track_name"`
	ArtistNames      string   `json:"artist_names"`
	AlbumName        string   `json:"album_name"`
	ReleaseDate      string   `json:"release_date"`
	ISRC             string   `json:"isrc,omitempty"`
	Popularity       int      `json:"popularity"`
	MainGenres       []string `json:"main_genres"`
	SubGenres        []string `json:"sub_genres"`
	PreviewSource    string   `json:"preview_source,omitempty"`
	LocalAudioPath   string   `json:"-"`
	S3Key            string   `json:"s3_key,omitempty"`
	PreviewFormat    string   `json:"preview_format"`
	AudioURL         string   `json:"audio_url,omitempty"`
	ExtractedTempo   float64  `json:"extracted_tempo"`
	ExtractedPitchHz float64  `json:"extracted_pitch_hz"`
	SpectralCentroid float64  `json:"spectral_centroid"`
	// Pre-stored fields for future Emotion & Lyrics search stretch goal
	Valence         *float64 `json:"valence,omitempty"`
	Energy          *float64 `json:"energy,omitempty"`
	Danceability    *float64 `json:"danceability,omitempty"`
	EmotionQuadrant *string  `json:"emotion_quadrant,omitempty"`
}

type IndexedTrack struct {
	Track       Track
	DSPVec      []float32
	DSPNorm     float32
	YAMNetVec   []float32 // Mean-centered & L2-normalized semantic vector
	YAMNetNorm  float32
	YAMNetRaw   []float32 // Original uncentered L2-normalized ReLU vector
	TimbreNorm  float32   // L2 norm of DSPVec[0:40]
	HarmonyNorm float32   // L2 norm of DSPVec[40:59]
	RhythmNorm  float32   // L2 norm of DSPVec[59:68]
}

type FeatureStats struct {
	DSPMean      []float32
	DSPStd       []float32
	YAMNetMean   []float32
	MainGenreDF  map[string]int
	SubGenreDF   map[string]int
}

type IndexData struct {
	Tracks []IndexedTrack
	ByID   map[string]int
	Stats  FeatureStats
}

func decodeFloat32Blob(b []byte) ([]float32, error) {
	if len(b)%4 != 0 {
		return nil, fmt.Errorf("invalid float32 blob byte length: %d", len(b))
	}
	n := len(b) / 4
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		bits := binary.LittleEndian.Uint32(b[i*4 : (i+1)*4])
		out[i] = math.Float32frombits(bits)
	}
	return out, nil
}

func L2Norm(v []float32) float32 {
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	return float32(math.Sqrt(sum))
}

func CenterAndNormalizeYAMNet(raw, mean []float32) ([]float32, float32) {
	out := make([]float32, len(raw))
	if len(mean) == len(raw) {
		for i := range raw {
			out[i] = raw[i] - mean[i]
		}
	} else {
		copy(out, raw)
	}
	norm := L2Norm(out)
	if norm > 1e-8 {
		inv := 1.0 / norm
		for i := range out {
			out[i] *= inv
		}
		norm = 1.0
	}
	return out, norm
}

func LoadIndex(dbPath string) (*IndexData, error) {
	dsn := fmt.Sprintf("file:%s?mode=ro", dbPath)
	conn, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("open sqlite: %w", err)
	}
	defer conn.Close()

	stats := FeatureStats{
		DSPMean:     make([]float32, DSPDim),
		DSPStd:      make([]float32, DSPDim),
		YAMNetMean:  make([]float32, YAMNetDim),
		MainGenreDF: make(map[string]int),
		SubGenreDF:  make(map[string]int),
	}
	for i := range stats.DSPStd {
		stats.DSPStd[i] = 1.0
	}

	var meanBlob, stdBlob []byte
	err = conn.QueryRow(`SELECT mean_vec, std_vec FROM feature_stats WHERE stat_key = 'dsp'`).Scan(&meanBlob, &stdBlob)
	if err == nil {
		if m, e1 := decodeFloat32Blob(meanBlob); e1 == nil && len(m) == DSPDim {
			stats.DSPMean = m
		}
		if s, e2 := decodeFloat32Blob(stdBlob); e2 == nil && len(s) == DSPDim {
			stats.DSPStd = s
		}
	}

	rows, err := conn.Query(`
		SELECT
			t.track_id, t.rank, t.track_name, t.artist_names,
			COALESCE(t.album_name, ''), COALESCE(t.release_date, ''), COALESCE(t.isrc, ''),
			COALESCE(t.popularity, 0), COALESCE(t.main_genres, '[]'), COALESCE(t.sub_genres, '[]'),
			COALESCE(t.preview_source, ''), COALESCE(t.local_audio_path, ''), COALESCE(t.s3_key, ''),
			COALESCE(t.preview_format, 'mp3'),
			COALESCE(t.extracted_tempo, 0), COALESCE(t.extracted_pitch_hz, 0), COALESCE(t.spectral_centroid, 0),
			t.valence, t.energy, t.danceability, t.emotion_quadrant,
			f.dsp_vec, f.yamnet_vec
		FROM tracks t
		INNER JOIN track_features f ON t.track_id = f.track_id
		ORDER BY COALESCE(t.popularity, 0) DESC, t.track_name ASC
	`)
	if err != nil {
		return nil, fmt.Errorf("query tracks: %w", err)
	}
	defer rows.Close()

	var tracks []IndexedTrack
	byID := make(map[string]int)
	yamMeanAcc := make([]float64, YAMNetDim)

	for rows.Next() {
		var tr Track
		var rank sql.NullInt64
		var mainGenresJSON, subGenresJSON string
		var valence, energy, dance sql.NullFloat64
		var quadrant sql.NullString
		var dspBlob, yamnetBlob []byte

		if err := rows.Scan(
			&tr.TrackID, &rank, &tr.TrackName, &tr.ArtistNames,
			&tr.AlbumName, &tr.ReleaseDate, &tr.ISRC,
			&tr.Popularity, &mainGenresJSON, &subGenresJSON,
			&tr.PreviewSource, &tr.LocalAudioPath, &tr.S3Key,
			&tr.PreviewFormat,
			&tr.ExtractedTempo, &tr.ExtractedPitchHz, &tr.SpectralCentroid,
			&valence, &energy, &dance, &quadrant,
			&dspBlob, &yamnetBlob,
		); err != nil {
			return nil, fmt.Errorf("scan row: %w", err)
		}

		if rank.Valid {
			r := int(rank.Int64)
			tr.Rank = &r
		}
		if valence.Valid {
			v := valence.Float64
			tr.Valence = &v
		}
		if energy.Valid {
			e := energy.Float64
			tr.Energy = &e
		}
		if dance.Valid {
			d := dance.Float64
			tr.Danceability = &d
		}
		if quadrant.Valid && quadrant.String != "" {
			q := quadrant.String
			tr.EmotionQuadrant = &q
		}

		_ = json.Unmarshal([]byte(mainGenresJSON), &tr.MainGenres)
		_ = json.Unmarshal([]byte(subGenresJSON), &tr.SubGenres)
		if tr.MainGenres == nil {
			tr.MainGenres = []string{}
		}
		if tr.SubGenres == nil {
			tr.SubGenres = []string{}
		}

		dspVec, err := decodeFloat32Blob(dspBlob)
		if err != nil || len(dspVec) != DSPDim {
			continue
		}
		yamRaw, err := decodeFloat32Blob(yamnetBlob)
		if err != nil || len(yamRaw) != YAMNetDim {
			continue
		}

		for i, v := range yamRaw {
			yamMeanAcc[i] += float64(v)
		}
		for _, mg := range tr.MainGenres {
			stats.MainGenreDF[mg]++
		}
		for _, sg := range tr.SubGenres {
			stats.SubGenreDF[sg]++
		}

		idx := len(tracks)
		tracks = append(tracks, IndexedTrack{
			Track:       tr,
			DSPVec:      dspVec,
			DSPNorm:     L2Norm(dspVec),
			YAMNetRaw:   yamRaw,
			TimbreNorm:  L2Norm(dspVec[:40]),
			HarmonyNorm: L2Norm(dspVec[40:59]),
			RhythmNorm:  L2Norm(dspVec[59:68]),
		})
		byID[tr.TrackID] = idx
	}

	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("rows iteration: %w", err)
	}

	// Mean-center YAMNet vectors to eliminate non-negative ReLU positive-orthant cone hubness
	if n := len(tracks); n > 0 {
		invN := 1.0 / float64(n)
		for i := range yamMeanAcc {
			stats.YAMNetMean[i] = float32(yamMeanAcc[i] * invN)
		}
		for i := range tracks {
			centered, cNorm := CenterAndNormalizeYAMNet(tracks[i].YAMNetRaw, stats.YAMNetMean)
			tracks[i].YAMNetVec = centered
			tracks[i].YAMNetNorm = cNorm
			tracks[i].YAMNetRaw = nil // Free 40 MB of raw uncentered vectors after centering
		}
	}

	return &IndexData{
		Tracks: tracks,
		ByID:   byID,
		Stats:  stats,
	}, nil
}
