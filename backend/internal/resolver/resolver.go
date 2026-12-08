package resolver

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"html"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"
)

type ResolvedAudio struct {
	Title       string `json:"title"`
	Artist      string `json:"artist"`
	Source      string `json:"source"`
	Filename    string `json:"filename"`
	PreviewURL  string `json:"preview_url,omitempty"`
	ArtworkURL  string `json:"artwork_url,omitempty"`
	AudioBytes  []byte `json:"-"`
}

type Resolver struct {
	httpClient *http.Client
}

func New() *Resolver {
	return &Resolver{
		httpClient: &http.Client{
			Timeout: 18 * time.Second,
		},
	}
}

var (
	reSpotifyTrack = regexp.MustCompile(`spotify\.com/(?:intl-[a-z-]+/)?track/([A-Za-z0-9]+)`)
	reDeezerTrack  = regexp.MustCompile(`deezer\.com/(?:[a-z]{2}/)?track/([0-9]+)`)
	reApplePathID  = regexp.MustCompile(`music\.apple\.com/[a-z]{2}/song/[^/]+/([0-9]+)`)
	reBracketNoise = regexp.MustCompile(`(?i)[\(\[\{]\s*(?:official\s*(?:music\s*)?(?:video|audio|lyric\s*video|visualizer)|lyrics?|hd|4k|hq|remastered[^)\]\}]*|feat\.?[^)\]\}]*|ft\.?[^)\]\}]*)\s*[\)\]\}]`)
	reHTMLTitle    = regexp.MustCompile(`(?is)<title[^>]*>(.*?)</title>`)
)

func (r *Resolver) ResolveInput(ctx context.Context, rawInput string) (*ResolvedAudio, error) {
	input := strings.TrimSpace(rawInput)
	if input == "" {
		return nil, errors.New("empty song URL or search query")
	}

	// If plain text search query (not a URL), search Deezer/iTunes directly
	if !strings.HasPrefix(strings.ToLower(input), "http://") && !strings.HasPrefix(strings.ToLower(input), "https://") {
		return r.searchPreviewByQuery(ctx, input, "text_search")
	}

	u, err := url.Parse(input)
	if err != nil {
		return nil, fmt.Errorf("invalid URL: %w", err)
	}
	host := strings.ToLower(u.Hostname())

	switch {
	case strings.Contains(host, "spotify.com"):
		return r.resolveSpotify(ctx, input)
	case strings.Contains(host, "music.apple.com") || strings.Contains(host, "itunes.apple.com"):
		return r.resolveAppleMusic(ctx, u)
	case strings.Contains(host, "deezer.com"):
		return r.resolveDeezer(ctx, input)
	case strings.Contains(host, "youtube.com") || strings.Contains(host, "youtu.be"):
		return r.resolveYouTube(ctx, input)
	default:
		return r.resolveDirectAudioURL(ctx, u)
	}
}

func (r *Resolver) resolveSpotify(ctx context.Context, trackURL string) (*ResolvedAudio, error) {
	if !reSpotifyTrack.MatchString(trackURL) {
		return nil, errors.New("please provide a Spotify track link (e.g. https://open.spotify.com/track/...)")
	}

	// 1. Fetch public Spotify oEmbed for title & thumbnail
	oembedURL := "https://open.spotify.com/oembed?url=" + url.QueryEscape(trackURL)
	var oembed struct {
		Title        string `json:"title"`
		ThumbnailURL string `json:"thumbnail_url"`
	}
	if err := r.getJSON(ctx, oembedURL, &oembed); err != nil {
		return nil, fmt.Errorf("spotify oembed lookup failed: %w", err)
	}

	title := strings.TrimSpace(oembed.Title)
	artist := ""

	// 2. Attempt lightweight page <title> fetch to extract Artist name ("Song - song and lyrics by Artist | Spotify")
	if pageTitle, err := r.fetchHTMLTitle(ctx, trackURL); err == nil && pageTitle != "" {
		// Common format: "Track Name - song and lyrics by Artist | Spotify" or "Track Name - Single by Artist | Spotify"
		cleaned := strings.TrimSuffix(pageTitle, "| Spotify")
		cleaned = strings.TrimSpace(cleaned)
		lower := strings.ToLower(cleaned)
		if idx := strings.Index(lower, " by "); idx > 0 {
			artistCandidate := strings.TrimSpace(cleaned[idx+4:])
			// If multiple artists separated by commas, keep primary
			if artistCandidate != "" {
				artist = artistCandidate
			}
		}
	}

	searchQuery := title
	if artist != "" {
		searchQuery = artist + " " + title
	}
	res, err := r.searchPreviewByQuery(ctx, searchQuery, "spotify_link")
	if err != nil {
		return nil, err
	}
	if oembed.ThumbnailURL != "" && res.ArtworkURL == "" {
		res.ArtworkURL = oembed.ThumbnailURL
	}
	return res, nil
}

func (r *Resolver) resolveAppleMusic(ctx context.Context, u *url.URL) (*ResolvedAudio, error) {
	trackID := u.Query().Get("i")
	if trackID == "" {
		if m := reApplePathID.FindStringSubmatch(u.String()); len(m) == 2 {
			trackID = m[1]
		} else {
			parts := strings.Split(strings.Trim(u.Path, "/"), "/")
			if len(parts) > 0 {
				last := parts[len(parts)-1]
				if isDigits(last) {
					trackID = last
				}
			}
		}
	}
	if trackID == "" {
		return nil, errors.New("could not extract track ID from Apple Music URL (use a song link with ?i=... or /song/...)")
	}

	lookupURL := "https://itunes.apple.com/lookup?id=" + url.QueryEscape(trackID) + "&entity=song"
	var payload struct {
		Results []struct {
			WrapperType string `json:"wrapperType"`
			Kind        string `json:"kind"`
			TrackName   string `json:"trackName"`
			ArtistName  string `json:"artistName"`
			PreviewURL  string `json:"previewUrl"`
			ArtworkURL  string `json:"artworkUrl100"`
		} `json:"results"`
	}
	if err := r.getJSON(ctx, lookupURL, &payload); err != nil {
		return nil, fmt.Errorf("apple music lookup failed: %w", err)
	}

	for _, item := range payload.Results {
		if item.PreviewURL != "" {
			audioBytes, ext, err := r.downloadBytes(ctx, item.PreviewURL)
			if err != nil {
				return nil, err
			}
			return &ResolvedAudio{
				Title:      item.TrackName,
				Artist:     item.ArtistName,
				Source:     "apple_music_link",
				Filename:   "apple_preview." + ext,
				PreviewURL: item.PreviewURL,
				ArtworkURL: item.ArtworkURL,
				AudioBytes: audioBytes,
			}, nil
		}
	}
	return nil, errors.New("no 30-second audio preview available on Apple Music for that URL")
}

func (r *Resolver) resolveDeezer(ctx context.Context, rawURL string) (*ResolvedAudio, error) {
	m := reDeezerTrack.FindStringSubmatch(rawURL)
	if len(m) < 2 {
		return nil, errors.New("could not extract track ID from Deezer URL")
	}
	apiURL := "https://api.deezer.com/track/" + m[1]
	var payload struct {
		Title   string `json:"title"`
		Preview string `json:"preview"`
		Artist  struct {
			Name string `json:"name"`
		} `json:"artist"`
		Album struct {
			CoverMedium string `json:"cover_medium"`
		} `json:"album"`
	}
	if err := r.getJSON(ctx, apiURL, &payload); err != nil {
		return nil, fmt.Errorf("deezer lookup failed: %w", err)
	}
	if payload.Preview == "" {
		return nil, errors.New("deezer track has no audio preview stream")
	}
	audioBytes, ext, err := r.downloadBytes(ctx, payload.Preview)
	if err != nil {
		return nil, err
	}
	return &ResolvedAudio{
		Title:      payload.Title,
		Artist:     payload.Artist.Name,
		Source:     "deezer_link",
		Filename:   "deezer_preview." + ext,
		PreviewURL: payload.Preview,
		ArtworkURL: payload.Album.CoverMedium,
		AudioBytes: audioBytes,
	}, nil
}

func (r *Resolver) resolveYouTube(ctx context.Context, ytURL string) (*ResolvedAudio, error) {
	// EC2-safe resolution: query YouTube's official oEmbed API (not bot-blocked on AWS IPs),
	// strip "(Official Music Video)" tags, and resolve the matching 30s studio preview via Deezer/iTunes.
	oembedURL := "https://www.youtube.com/oembed?format=json&url=" + url.QueryEscape(ytURL)
	var oembed struct {
		Title        string `json:"title"`
		AuthorName   string `json:"author_name"`
		ThumbnailURL string `json:"thumbnail_url"`
	}
	if err := r.getJSON(ctx, oembedURL, &oembed); err != nil {
		return nil, fmt.Errorf("youtube metadata lookup failed: %w", err)
	}

	cleanedTitle := reBracketNoise.ReplaceAllString(oembed.Title, " ")
	cleanedTitle = strings.ReplaceAll(cleanedTitle, " - ", " ")
	cleanedTitle = strings.Join(strings.Fields(cleanedTitle), " ")
	if cleanedTitle == "" {
		cleanedTitle = oembed.Title
	}
	// Append channel name stripped of "VEVO" / "- Topic" if title doesn't already include artist
	author := strings.TrimSuffix(oembed.AuthorName, " - Topic")
	author = strings.TrimSuffix(author, "VEVO")
	author = strings.TrimSpace(author)
	query := cleanedTitle
	if author != "" && !strings.Contains(strings.ToLower(cleanedTitle), strings.ToLower(author)) {
		query = author + " " + cleanedTitle
	}

	res, err := r.searchPreviewByQuery(ctx, query, "youtube_link_matched")
	if err != nil {
		return nil, fmt.Errorf("matched YouTube title %q but could not find studio audio preview: %w", oembed.Title, err)
	}
	if res.ArtworkURL == "" {
		res.ArtworkURL = oembed.ThumbnailURL
	}
	return res, nil
}

func (r *Resolver) resolveDirectAudioURL(ctx context.Context, u *url.URL) (*ResolvedAudio, error) {
	if err := validatePublicHost(ctx, u.Hostname()); err != nil {
		return nil, err
	}
	audioBytes, ext, err := r.downloadBytes(ctx, u.String())
	if err != nil {
		return nil, err
	}
	return &ResolvedAudio{
		Title:      u.Path,
		Artist:     u.Hostname(),
		Source:     "direct_audio_url",
		Filename:   "remote_audio." + ext,
		AudioBytes: audioBytes,
	}, nil
}

func (r *Resolver) searchPreviewByQuery(ctx context.Context, query, sourceTag string) (*ResolvedAudio, error) {
	// 1. Deezer Search API
	dzURL := "https://api.deezer.com/search?limit=3&q=" + url.QueryEscape(query)
	var dz struct {
		Data []struct {
			Title   string `json:"title"`
			Preview string `json:"preview"`
			Artist  struct {
				Name string `json:"name"`
			} `json:"artist"`
			Album struct {
				CoverMedium string `json:"cover_medium"`
			} `json:"album"`
		} `json:"data"`
	}
	if err := r.getJSON(ctx, dzURL, &dz); err == nil {
		for _, item := range dz.Data {
			if item.Preview != "" {
				if b, ext, err := r.downloadBytes(ctx, item.Preview); err == nil {
					return &ResolvedAudio{
						Title:      item.Title,
						Artist:     item.Artist.Name,
						Source:     sourceTag,
						Filename:   "preview." + ext,
						PreviewURL: item.Preview,
						ArtworkURL: item.Album.CoverMedium,
						AudioBytes: b,
					}, nil
				}
			}
		}
	}

	// 2. iTunes Search API fallback
	itURL := "https://itunes.apple.com/search?media=music&entity=song&limit=3&term=" + url.QueryEscape(query)
	var it struct {
		Results []struct {
			TrackName  string `json:"trackName"`
			ArtistName string `json:"artistName"`
			PreviewURL string `json:"previewUrl"`
			ArtworkURL string `json:"artworkUrl100"`
		} `json:"results"`
	}
	if err := r.getJSON(ctx, itURL, &it); err == nil {
		for _, item := range it.Results {
			if item.PreviewURL != "" {
				if b, ext, err := r.downloadBytes(ctx, item.PreviewURL); err == nil {
					return &ResolvedAudio{
						Title:      item.TrackName,
						Artist:     item.ArtistName,
						Source:     sourceTag,
						Filename:   "preview." + ext,
						PreviewURL: item.PreviewURL,
						ArtworkURL: item.ArtworkURL,
						AudioBytes: b,
					}, nil
				}
			}
		}
	}

	return nil, fmt.Errorf("no 30-second audio preview found for %q — try uploading an audio file directly", query)
}

func (r *Resolver) getJSON(ctx context.Context, targetURL string, out any) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "RecTune-MMDB/1.0")
	resp, err := r.httpClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("HTTP %d from %s", resp.StatusCode, targetURL)
	}
	return json.NewDecoder(io.LimitReader(resp.Body, 2*1024*1024)).Decode(out)
}

func (r *Resolver) fetchHTMLTitle(ctx context.Context, targetURL string) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (compatible; RecTuneBot/1.0)")
	resp, err := r.httpClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	buf, err := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	if err != nil {
		return "", err
	}
	m := reHTMLTitle.FindSubmatch(buf)
	if len(m) < 2 {
		return "", nil
	}
	return html.UnescapeString(strings.TrimSpace(string(m[1]))), nil
}

func (r *Resolver) downloadBytes(ctx context.Context, targetURL string) ([]byte, string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, targetURL, nil)
	if err != nil {
		return nil, "", err
	}
	req.Header.Set("User-Agent", "RecTune-MMDB/1.0")
	resp, err := r.httpClient.Do(req)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, "", fmt.Errorf("download failed with HTTP %d", resp.StatusCode)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 25*1024*1024))
	if err != nil {
		return nil, "", err
	}
	if len(data) < 2048 {
		return nil, "", errors.New("downloaded audio stream was empty or too short")
	}

	ext := "mp3"
	lowerURL := strings.ToLower(targetURL)
	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	switch {
	case strings.Contains(lowerURL, ".m4a") || strings.Contains(ct, "mp4") || strings.Contains(ct, "m4a"):
		ext = "m4a"
	case strings.Contains(lowerURL, ".wav") || strings.Contains(ct, "wav"):
		ext = "wav"
	case strings.Contains(lowerURL, ".ogg") || strings.Contains(ct, "ogg"):
		ext = "ogg"
	case strings.Contains(lowerURL, ".flac") || strings.Contains(ct, "flac"):
		ext = "flac"
	}
	return data, ext, nil
}

// validatePublicHost blocks private, loopback, and AWS IMDS link-local (169.254.169.254) addresses.
func validatePublicHost(ctx context.Context, host string) error {
	ips, err := net.DefaultResolver.LookupIPAddr(ctx, host)
	if err != nil {
		return fmt.Errorf("resolve host %q: %w", host, err)
	}
	for _, addr := range ips {
		ip := addr.IP
		if ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsUnspecified() {
			return errors.New("blocked private or internal network URL")
		}
	}
	return nil
}

func isDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, ch := range s {
		if ch < '0' || ch > '9' {
			return false
		}
	}
	return true
}
