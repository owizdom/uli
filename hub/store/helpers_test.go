package store_test

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"uli/hub/jobs"
)

func noPanic(t *testing.T) {
	t.Helper()
	if r := recover(); r != nil {
		t.Fatalf("panicked: %v", r)
	}
}

func sum(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func sample(id, name string, created time.Time) *jobs.Job {
	start := created.Add(2 * time.Second)
	cfg := jobs.DefaultConfig()
	return &jobs.Job{
		ID: id, Name: name, Base: "qwen3.5-9b", State: jobs.Training,
		CreatedAt: created, StartedAt: &start,
		Config:   cfg,
		Dataset:  jobs.Dataset{SHA256: "abc", Bytes: 100, Rows: 10, Labels: 3, System: "S"},
		Totals:   jobs.Work{MicroSteps: 30, Updates: 8},
		Node:     "n1",
		Instance: "i1",
		Anchor:   &jobs.Anchor{At: start, Updates: 0},
		Progress: jobs.Progress{MicroSteps: 12, Updates: 3},
		Losses:   []float64{0.5, 0.25, 0.125},
		Checkpoint: &jobs.Checkpoint{
			Updates: 2, MicroSteps: 8, SHA256: "def", Bytes: 50, At: start.Add(time.Minute), WriteSeconds: 0.2,
		},
		Resumes: []jobs.Resume{{At: start.Add(time.Hour), FromUpdates: 2}},
		Eval:    jobs.Eval{Base: &jobs.EvalResult{Correct: 1, Total: 10, At: start}},
	}
}

func asJSON(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func names(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, e := range entries {
		out = append(out, e.Name())
	}
	return out
}

func jobDir(hub, id string) string { return filepath.Join(hub, "jobs", id) }
