// Package store keeps the hub's files: job records, datasets, checkpoints and adapters.
package store

import (
	"errors"
	"io"
	"sync"

	"uli/hub/jobs"
	"uli/hub/wire"
)

var errUnimplemented = errors.New("store: unimplemented")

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

// Store is the hub directory.
type Store struct {
	mu  sync.Mutex
	dir string
}

// Open opens or creates the hub directory dir and loads every job record in it.
func Open(dir string) (*Store, error) { return nil, errUnimplemented }

// Jobs returns every job in creation order.
func (s *Store) Jobs() []*jobs.Job { panic(errUnimplemented) }

// SaveJob writes the job record.
func (s *Store) SaveJob(j *jobs.Job) error { return errUnimplemented }

// WriteDataset writes a job's dataset file.
func (s *Store) WriteDataset(id string, data []byte) error { return errUnimplemented }

// DatasetPath is the path of a job's dataset file.
func (s *Store) DatasetPath(id string) string { panic(errUnimplemented) }

// WriteCheckpoint writes a job's checkpoint from r after checking its sha256 and size, and returns its size.
func (s *Store) WriteCheckpoint(id string, r io.Reader, sha256 string, limit int64) (int64, error) {
	return 0, errUnimplemented
}

// CheckpointPath is the path of a job's checkpoint file.
func (s *Store) CheckpointPath(id string) string { panic(errUnimplemented) }

// WriteAdapter writes an adapter and its record from r after checking its sha256 and size.
func (s *Store) WriteAdapter(rec AdapterRecord, r io.Reader, limit int64) error {
	return errUnimplemented
}

// Adapter returns an adapter's record and file path, and whether it exists.
func (s *Store) Adapter(id string) (AdapterRecord, string, bool) { panic(errUnimplemented) }

// DeleteJobFiles removes a job's dataset and checkpoint and keeps its record.
func (s *Store) DeleteJobFiles(id string) error { return errUnimplemented }
