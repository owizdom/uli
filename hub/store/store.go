// Package store keeps the hub's files: job records, datasets, checkpoints and adapters.
package store

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"sync"

	"uli/hub/jobs"
	"uli/hub/wire"
)

// ErrChecksum is returned when uploaded bytes do not hash to the sha256 sent with them.
var ErrChecksum = errors.New("store: checksum mismatch")

// ErrTooLarge is returned when an upload exceeds its size limit.
var ErrTooLarge = errors.New("store: upload too large")

// AdapterRecord is the hub's record of a stored adapter.
type AdapterRecord struct {
	ID           string            `json:"id"`
	Base         string            `json:"base"`
	SHA256       string            `json:"sha256"`
	System       string            `json:"system"`
	Job          string            `json:"job"`
	BaseIdentity wire.BaseIdentity `json:"baseIdentity"`
	Bytes        int64             `json:"bytes"`
	Rank         int               `json:"rank"`
	Scale        float64           `json:"scale"`
}

// jobIDPattern is the only job id form the hub accepts: "j-" and eight lowercase hex digits,
// the format api.Server.newID produces (hub/api/jobs.go). The node enforces the same rule.
var jobIDPattern = regexp.MustCompile(`^j-[0-9a-f]{8}$`)

// Store is the hub directory.
type Store struct {
	mu   sync.Mutex
	dir  string
	jobs map[string]*jobs.Job
}

// Open opens or creates the hub directory dir and loads every job record in it.
func Open(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	s := &Store{dir: dir, jobs: map[string]*jobs.Job{}}
	entries, err := os.ReadDir(filepath.Join(dir, "jobs"))
	if err != nil && !os.IsNotExist(err) {
		return nil, err
	}
	for _, e := range entries {
		raw, err := os.ReadFile(filepath.Join(dir, "jobs", e.Name(), "job.json"))
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		var j jobs.Job
		if err := json.Unmarshal(raw, &j); err != nil {
			return nil, err
		}
		if !jobIDPattern.MatchString(j.ID) {
			log.Printf("store: skipping %s: job id %q is not j-<8 hex>", e.Name(), j.ID)
			continue
		}
		s.jobs[j.ID] = &j
	}
	return s, nil
}

// Jobs returns every job in creation order.
func (s *Store) Jobs() []*jobs.Job {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]*jobs.Job, 0, len(s.jobs))
	for _, j := range s.jobs {
		out = append(out, j)
	}
	sort.Slice(out, func(a, b int) bool {
		if !out[a].CreatedAt.Equal(out[b].CreatedAt) {
			return out[a].CreatedAt.Before(out[b].CreatedAt)
		}
		return out[a].ID < out[b].ID
	})
	return out
}

func (s *Store) jobDir(id string) string { return filepath.Join(s.dir, "jobs", id) }

func (s *Store) adapterDir(id string) string { return filepath.Join(s.dir, "adapters", id) }

// writeFile writes data to path through a temporary file in the same directory and a rename.
func writeFile(path string, data []byte, mode os.FileMode) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, mode); err != nil {
		return err
	}
	if err := os.Chmod(tmp, mode); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

// writeStream copies r to path through a temporary file, refusing more than limit bytes or a sha256 other than want.
// It returns the byte count; on any error the temporary file is removed and path is untouched.
func writeStream(path string, r io.Reader, want string, limit int64, mode os.FileMode) (int64, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return 0, err
	}
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp-*")
	if err != nil {
		return 0, err
	}
	tmp := f.Name()
	fail := func(err error) (int64, error) {
		_ = f.Close()
		_ = os.Remove(tmp)
		return 0, err
	}
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(r, limit+1))
	if err != nil {
		return fail(err)
	}
	if n > limit {
		return fail(ErrTooLarge)
	}
	if hex.EncodeToString(h.Sum(nil)) != want {
		return fail(ErrChecksum)
	}
	if err := f.Chmod(mode); err != nil {
		return fail(err)
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return 0, err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return 0, err
	}
	return n, nil
}

// SaveJob writes the job record.
func (s *Store) SaveJob(j *jobs.Job) error {
	raw, err := json.Marshal(j)
	if err != nil {
		return err
	}
	if err := writeFile(filepath.Join(s.jobDir(j.ID), "job.json"), raw, 0o600); err != nil {
		return err
	}
	s.mu.Lock()
	s.jobs[j.ID] = j
	s.mu.Unlock()
	return nil
}

// WriteDataset writes a job's dataset file.
func (s *Store) WriteDataset(id string, data []byte) error {
	return writeFile(s.DatasetPath(id), data, 0o600)
}

// DatasetPath is the path of a job's dataset file.
func (s *Store) DatasetPath(id string) string {
	return filepath.Join(s.jobDir(id), "dataset.jsonl")
}

// WriteCheckpoint writes a job's checkpoint from r after checking its sha256 and size, and returns its size.
func (s *Store) WriteCheckpoint(id string, r io.Reader, sha256 string, limit int64) (int64, error) {
	return writeStream(s.CheckpointPath(id), r, sha256, limit, 0o600)
}

// CheckpointPath is the path of a job's checkpoint file.
func (s *Store) CheckpointPath(id string) string {
	return filepath.Join(s.jobDir(id), "checkpoint.safetensors")
}

// WriteAdapter writes an adapter and its record from r after checking its sha256 and size.
// The stored record's Bytes is the size actually written.
func (s *Store) WriteAdapter(rec AdapterRecord, r io.Reader, limit int64) error {
	dir := s.adapterDir(rec.ID)
	n, err := writeStream(filepath.Join(dir, "adapter.safetensors"), r, rec.SHA256, limit, 0o600)
	if err != nil {
		return err
	}
	rec.Bytes = n
	raw, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	return writeFile(filepath.Join(dir, "adapter.json"), raw, 0o600)
}

// Adapter returns an adapter's record and file path, and whether it exists.
func (s *Store) Adapter(id string) (AdapterRecord, string, bool) {
	dir := s.adapterDir(id)
	raw, err := os.ReadFile(filepath.Join(dir, "adapter.json"))
	if err != nil {
		return AdapterRecord{}, "", false
	}
	var rec AdapterRecord
	if json.Unmarshal(raw, &rec) != nil {
		return AdapterRecord{}, "", false
	}
	return rec, filepath.Join(dir, "adapter.safetensors"), true
}

// DeleteJobFiles removes a job's dataset and checkpoint and keeps its record.
func (s *Store) DeleteJobFiles(id string) error {
	for _, p := range []string{s.DatasetPath(id), s.CheckpointPath(id)} {
		if err := os.Remove(p); err != nil && !os.IsNotExist(err) {
			return err
		}
	}
	return nil
}

// DeleteAdapter removes an adapter's directory.
func (s *Store) DeleteAdapter(id string) error {
	return os.RemoveAll(s.adapterDir(id))
}
