package s3client

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/service/s3"
)

type cachedURL struct {
	url       string
	expiresAt time.Time
}

type Manager struct {
	bucket     string
	dbKey      string
	presignTTL time.Duration
	client     *s3.Client
	presigner  *s3.PresignClient
	mu         sync.RWMutex
	cache      map[string]cachedURL
}

func NewManager(ctx context.Context, region, bucket, dbKey string, ttlSeconds int) (*Manager, error) {
	if ttlSeconds <= 0 {
		ttlSeconds = 3600
	}
	m := &Manager{
		bucket:     bucket,
		dbKey:      dbKey,
		presignTTL: time.Duration(ttlSeconds) * time.Second,
		cache:      make(map[string]cachedURL),
	}
	if bucket == "" {
		return m, nil
	}
	cfg, err := config.LoadDefaultConfig(ctx, config.WithRegion(region))
	if err != nil {
		return nil, fmt.Errorf("load aws config: %w", err)
	}
	m.client = s3.NewFromConfig(cfg)
	m.presigner = s3.NewPresignClient(m.client)
	return m, nil
}

func (m *Manager) Enabled() bool {
	return m != nil && m.bucket != "" && m.presigner != nil
}

// BootstrapDBIfMissing downloads s3://<bucket>/<dbKey> to localDBPath on EC2 startup if missing.
func (m *Manager) BootstrapDBIfMissing(ctx context.Context, localDBPath string) error {
	if !m.Enabled() || m.dbKey == "" {
		return nil
	}
	if info, err := os.Stat(localDBPath); err == nil && info.Size() > 0 {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(localDBPath), 0o755); err != nil {
		return err
	}
	out, err := m.client.GetObject(ctx, &s3.GetObjectInput{
		Bucket: aws.String(m.bucket),
		Key:    aws.String(m.dbKey),
	})
	if err != nil {
		return fmt.Errorf("download db snapshot s3://%s/%s: %w", m.bucket, m.dbKey, err)
	}
	defer out.Body.Close()

	tmpPath := localDBPath + ".tmp"
	f, err := os.Create(tmpPath)
	if err != nil {
		return err
	}
	if _, err := io.Copy(f, out.Body); err != nil {
		f.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmpPath, localDBPath)
}

func (m *Manager) PresignAudioURL(ctx context.Context, s3Key string) (string, error) {
	if !m.Enabled() || s3Key == "" {
		return "", nil
	}

	now := time.Now()
	m.mu.RLock()
	if c, ok := m.cache[s3Key]; ok && now.Add(5*time.Minute).Before(c.expiresAt) {
		m.mu.RUnlock()
		return c.url, nil
	}
	m.mu.RUnlock()

	req, err := m.presigner.PresignGetObject(ctx, &s3.GetObjectInput{
		Bucket: aws.String(m.bucket),
		Key:    aws.String(s3Key),
	}, s3.WithPresignExpires(m.presignTTL))
	if err != nil {
		return "", err
	}

	m.mu.Lock()
	m.cache[s3Key] = cachedURL{
		url:       req.URL,
		expiresAt: now.Add(m.presignTTL),
	}
	m.mu.Unlock()
	return req.URL, nil
}
