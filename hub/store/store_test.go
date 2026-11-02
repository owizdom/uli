package store_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"uli/hub/jobs"
	"uli/hub/store"
	"uli/hub/wire"
)

var t0 = time.Date(2026, 10, 30, 20, 0, 0, 0, time.UTC)

func TestHS1_OpenSaveReopen(t *testing.T) {
	defer noPanic(t)
	dir := filepath.Join(t.TempDir(), "hub")
	st, err := store.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(dir)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o700 {
		t.Errorf("directory mode = %v, want 0700", info.Mode().Perm())
	}
	later := sample("j-aaaaaaaa", "later", t0.Add(time.Hour))
	earlier := sample("j-bbbbbbbb", "earlier", t0)
	if err := st.SaveJob(later); err != nil {
		t.Fatal(err)
	}
	if err := st.SaveJob(earlier); err != nil {
		t.Fatal(err)
	}

	st2, err := store.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	got := st2.Jobs()
	if len(got) != 2 {
		t.Fatalf("reloaded %d jobs, want 2", len(got))
	}
	if got[0].ID != earlier.ID || got[1].ID != later.ID {
		t.Errorf("order = %s, %s, want creation order %s, %s", got[0].ID, got[1].ID, earlier.ID, later.ID)
	}
	if asJSON(t, got[0]) != asJSON(t, earlier) || asJSON(t, got[1]) != asJSON(t, later) {
		t.Errorf("reloaded jobs differ from the saved ones:\n%s\n%s", asJSON(t, got[0]), asJSON(t, earlier))
	}
}

func TestHS2_IgnoresTempFile(t *testing.T) {
	defer noPanic(t)
	dir := t.TempDir()
	st, err := store.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	j := sample("j-aaaaaaaa", "one", t0)
	if err := st.SaveJob(j); err != nil {
		t.Fatal(err)
	}
	tmp := filepath.Join(jobDir(dir, j.ID), "job.json.tmp")
	if err := os.WriteFile(tmp, []byte(`{"id":"j-aaaaaaaa","name":"torn`), 0o600); err != nil {
		t.Fatal(err)
	}
	st2, err := store.Open(dir)
	if err != nil {
		t.Fatalf("Open with a leftover temp file: %v", err)
	}
	got := st2.Jobs()
	if len(got) != 1 || asJSON(t, got[0]) != asJSON(t, j) {
		t.Errorf("jobs = %s, want the saved record", asJSON(t, got))
	}
}

func TestHS3_ChecksumMismatchKeepsEarlierFile(t *testing.T) {
	defer noPanic(t)
	st, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	good := bytes.Repeat([]byte("good"), 100)
	n, err := st.WriteCheckpoint("j-aaaaaaaa", bytes.NewReader(good), sum(good), 1<<20)
	if err != nil || n != int64(len(good)) {
		t.Fatalf("good write = %d, %v", n, err)
	}
	path := st.CheckpointPath("j-aaaaaaaa")
	dir := filepath.Dir(path)
	before := names(t, dir)

	other := bytes.Repeat([]byte("evil"), 100)
	_, err = st.WriteCheckpoint("j-aaaaaaaa", bytes.NewReader(other), sum(good), 1<<20)
	if !errors.Is(err, store.ErrChecksum) {
		t.Fatalf("error = %v, want ErrChecksum", err)
	}
	got, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(got, good) {
		t.Errorf("earlier checkpoint changed or is gone: %v", err)
	}
	after := names(t, dir)
	if !reflect.DeepEqual(before, after) {
		t.Errorf("directory entries %v, want %v, so no temp file is left", after, before)
	}
}

func TestHS4_TooLarge(t *testing.T) {
	defer noPanic(t)
	st, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	data := bytes.Repeat([]byte("x"), 1000)
	_, err = st.WriteCheckpoint("j-aaaaaaaa", bytes.NewReader(data), sum(data), 999)
	if !errors.Is(err, store.ErrTooLarge) {
		t.Fatalf("error = %v, want ErrTooLarge", err)
	}
	if _, err := os.Stat(st.CheckpointPath("j-aaaaaaaa")); !os.IsNotExist(err) {
		t.Errorf("checkpoint file exists after a refused upload: %v", err)
	}
	if entries, err := os.ReadDir(filepath.Dir(st.CheckpointPath("j-aaaaaaaa"))); err == nil && len(entries) != 0 {
		t.Errorf("job directory holds %v after a refused upload", names(t, filepath.Dir(st.CheckpointPath("j-aaaaaaaa"))))
	}
}

func TestHS5_AdapterRoundTrip(t *testing.T) {
	defer noPanic(t)
	st, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	data := bytes.Repeat([]byte("adapter"), 200)
	rec := store.AdapterRecord{
		ID: "banking77", Base: "qwen3.5-9b", SHA256: sum(data), System: "S", Job: "j-aaaaaaaa",
		BaseIdentity: wire.BaseIdentity{Artifact: "Qwen3.5-9B-MLX-4bit-mtp", Revision: "556dcba57d", WeightHash: "w"},
		Bytes:        int64(len(data)), Rank: 8, Scale: 10,
	}
	if err := st.WriteAdapter(rec, bytes.NewReader(data), 1<<20); err != nil {
		t.Fatal(err)
	}
	got, path, ok := st.Adapter("banking77")
	if !ok {
		t.Fatal("adapter not found")
	}
	if !reflect.DeepEqual(got, rec) {
		t.Errorf("record = %+v, want %+v", got, rec)
	}
	file, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if sum(file) != rec.SHA256 {
		t.Errorf("file hashes to %s, want %s", sum(file), rec.SHA256)
	}
	if _, _, ok := st.Adapter("missing"); ok {
		t.Error("an adapter that was never written is found")
	}
	bad := rec
	bad.ID = "other"
	if err := st.WriteAdapter(bad, bytes.NewReader([]byte("different")), 1<<20); !errors.Is(err, store.ErrChecksum) {
		t.Errorf("wrong checksum error = %v, want ErrChecksum", err)
	}
	if _, _, ok := st.Adapter("other"); ok {
		t.Error("an adapter with a wrong checksum is stored")
	}
}

func TestHS6_DeleteJobFiles(t *testing.T) {
	defer noPanic(t)
	dir := t.TempDir()
	st, err := store.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	j := sample("j-aaaaaaaa", "one", t0)
	if err := st.SaveJob(j); err != nil {
		t.Fatal(err)
	}
	if err := st.WriteDataset(j.ID, []byte("rows")); err != nil {
		t.Fatal(err)
	}
	ck := []byte("checkpoint")
	if _, err := st.WriteCheckpoint(j.ID, bytes.NewReader(ck), sum(ck), 1<<20); err != nil {
		t.Fatal(err)
	}
	if err := st.DeleteJobFiles(j.ID); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{st.DatasetPath(j.ID), st.CheckpointPath(j.ID)} {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Errorf("%s still exists: %v", p, err)
		}
	}
	if _, err := os.Stat(filepath.Join(jobDir(dir, j.ID), "job.json")); err != nil {
		t.Errorf("job.json is gone: %v", err)
	}
	st2, err := store.Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	if got := st2.Jobs(); len(got) != 1 || !strings.Contains(asJSON(t, got[0]), j.ID) {
		t.Errorf("job record not kept: %s", asJSON(t, got))
	}
}

func TestHS7_DatasetMode(t *testing.T) {
	defer noPanic(t)
	st, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	data := []byte("row one\nrow two\n")
	if err := st.WriteDataset("j-aaaaaaaa", data); err != nil {
		t.Fatal(err)
	}
	path := st.DatasetPath("j-aaaaaaaa")
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Errorf("dataset mode = %v, want 0600", info.Mode().Perm())
	}
	got, _ := os.ReadFile(path)
	if !bytes.Equal(got, data) {
		t.Errorf("dataset bytes differ")
	}
}

// Design 0007 JG3: a job.json whose id breaks ^j-[0-9a-f]{8}$ is not loaded, the rest are.
func TestJG3_OpenRefusesBadJobID(t *testing.T) {
	defer noPanic(t)
	dir := t.TempDir()
	good := map[string]string{"j-0123abcd": "good-a", "j-00000001": "good-b"}
	bad := []string{"..", ".", "../x", "a/b", "J-0000000A", "j-0000000", "j-000000001", "j-0000000g", strings.Repeat("a", 200)}

	write := func(folder string, j *jobs.Job) {
		d := filepath.Join(dir, "jobs", folder)
		if err := os.MkdirAll(d, 0o700); err != nil {
			t.Fatal(err)
		}
		raw, err := json.Marshal(j)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(d, "job.json"), raw, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for id, name := range good {
		write(id, sample(id, name, t0))
	}
	for i, id := range bad {
		write(fmt.Sprintf("bad-%d", i), sample(id, fmt.Sprintf("evil-%d", i), t0))
	}

	s, err := store.Open(dir)
	if err != nil {
		t.Fatalf("Open must skip a bad record and load the rest, got error: %v", err)
	}
	got := map[string]bool{}
	for _, j := range s.Jobs() {
		got[j.ID] = true
	}
	for id := range good {
		if !got[id] {
			t.Errorf("valid job %q was not loaded", id)
		}
	}
	for _, id := range bad {
		if got[id] {
			t.Errorf("job with id %q was loaded", id)
		}
	}
	if len(got) != len(good) {
		t.Errorf("loaded %d jobs, want %d", len(got), len(good))
	}
}
