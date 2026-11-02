package api

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"

	"uli/hub/jobs"
	"uli/hub/store"
	"uli/hub/wire"
)

// configFromQuery returns the defaults overridden by the request's parameters.
func configFromQuery(r *http.Request) (wire.JobConfig, error) {
	cfg := jobs.DefaultConfig()
	q := r.URL.Query()
	c := &cfg
	for _, p := range []struct {
		name string
		set  func(string) error
	}{
		{"epochs", func(v string) (e error) { c.Epochs, e = strconv.Atoi(v); return }},
		{"decay_epochs", func(v string) (e error) { c.DecayEpochs, e = strconv.Atoi(v); return }},
		{"learning_rate", func(v string) (e error) { c.LearningRate, e = strconv.ParseFloat(v, 64); return }},
		{"seed", func(v string) (e error) { c.Seed, e = strconv.ParseUint(v, 10, 64); return }},
		{"checkpoint_every", func(v string) (e error) { c.CheckpointEvery, e = strconv.Atoi(v); return }},
	} {
		if v := q.Get(p.name); v != "" {
			if e := p.set(v); e != nil {
				return cfg, fmt.Errorf("%s: %v", p.name, e)
			}
		}
	}
	return cfg, jobs.ValidateConfig(cfg)
}

func (s *Server) createJob(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	name, base := q.Get("name"), q.Get("base")
	if name == "" || base == "" {
		fail(w, http.StatusBadRequest, "invalid_request", "name and base are required")
		return
	}
	if err := jobs.ValidateName(name); err != nil {
		fail(w, http.StatusBadRequest, "invalid_name", err.Error())
		return
	}
	cfg, err := configFromQuery(r)
	if err != nil {
		fail(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	data, ok := readBody(w, r, maxDataset)
	if !ok {
		return
	}
	ds, bad := jobs.ParseDataset(data)
	if len(bad) > 0 {
		fail(w, http.StatusBadRequest, "invalid_dataset", fmt.Sprintf("line %d: %s", bad[0].Line, bad[0].Reason))
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.find(name) != nil {
		fail(w, http.StatusConflict, "name_taken", "a job with this name exists")
		return
	}
	id, err := s.newID()
	if err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	micro, updates := jobs.Totals(ds.Rows, cfg)
	j := &jobs.Job{
		Owner: caller(r), ID: id, Name: name, Base: base, State: jobs.Queued, CreatedAt: s.now(),
		Config: cfg, Dataset: ds, Totals: jobs.Work{MicroSteps: micro, Updates: updates},
		Losses: []float64{}, Resumes: []jobs.Resume{},
	}
	if err := s.st.WriteDataset(id, data); err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	if err := s.st.SaveJob(j); err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	s.recordCreated(j)
	reply(w, http.StatusCreated, s.view(j))
}

// newID returns an unused job id. The caller holds s.mu.
func (s *Server) newID() (string, error) {
	for {
		var b [4]byte
		if _, err := rand.Read(b[:]); err != nil {
			return "", err
		}
		id := "j-" + hex.EncodeToString(b[:])
		if s.find(id) == nil {
			return id, nil
		}
	}
}

func (s *Server) listJobs(w http.ResponseWriter, who string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	all := s.st.Jobs()
	sort.SliceStable(all, func(a, b int) bool { return all[a].CreatedAt.After(all[b].CreatedAt) })
	out := make([]jobs.Job, 0, len(all))
	for _, j := range all {
		if !visible(j, who) {
			continue
		}
		out = append(out, s.view(j))
	}
	reply(w, http.StatusOK, out)
}

func (s *Server) getJob(w http.ResponseWriter, ref, who string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	j := s.find(ref)
	if j == nil || !visible(j, who) {
		notFound(w)
		return
	}
	reply(w, http.StatusOK, s.view(j))
}

func (s *Server) cancelJob(w http.ResponseWriter, ref, who string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	j := s.find(ref)
	if j == nil || !visible(j, who) {
		notFound(w)
		return
	}
	wasQueued := j.State == jobs.Queued
	if err := j.To(jobs.Cancelled, s.now()); err != nil {
		fail(w, http.StatusConflict, "job_finished", "the job is already "+string(j.State))
		return
	}
	// A queued job never reached a node, so nothing is left to confirm.
	j.DataDeleted = wasQueued
	if err := s.st.DeleteJobFiles(j.ID); err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	if err := s.st.SaveJob(j); err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	s.recordEnded(j)
	reply(w, http.StatusOK, s.view(j))
}

func (s *Server) recordEval(w http.ResponseWriter, r *http.Request, ref string) {
	var req struct {
		Model   string `json:"model"`
		Correct int    `json:"correct"`
		Total   int    `json:"total"`
	}
	body, ok := readBody(w, r, maxControl)
	if !ok {
		return
	}
	if err := json.Unmarshal(body, &req); err != nil || req.Model == "" || req.Total < 1 || req.Correct < 0 || req.Correct > req.Total {
		fail(w, http.StatusBadRequest, "invalid_request", `body must be {"model", "correct", "total"}`)
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	j := s.find(ref)
	if j == nil || !visible(j, caller(r)) {
		notFound(w)
		return
	}
	res := &jobs.EvalResult{Correct: req.Correct, Total: req.Total, At: s.now()}
	if strings.Contains(req.Model, ":") {
		j.Eval.Adapter = res
	} else {
		j.Eval.Base = res
	}
	if err := s.st.SaveJob(j); err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	side := "base"
	if strings.Contains(req.Model, ":") {
		side = "adapter"
	}
	s.emitEval(j, side, req.Correct, req.Total)
	reply(w, http.StatusOK, s.view(j))
}

func (s *Server) getDataset(w http.ResponseWriter, r *http.Request, ref string) {
	s.mu.Lock()
	j := s.find(ref)
	if j == nil {
		s.mu.Unlock()
		notFound(w)
		return
	}
	id, sha := j.ID, j.Dataset.SHA256
	s.mu.Unlock()
	s.serveFile(w, r, s.st.DatasetPath(id), sha)
}

func (s *Server) getCheckpoint(w http.ResponseWriter, r *http.Request, ref string) {
	s.mu.Lock()
	j := s.find(ref)
	if j == nil {
		s.mu.Unlock()
		notFound(w)
		return
	}
	if j.Checkpoint == nil {
		s.mu.Unlock()
		fail(w, http.StatusNotFound, "checkpoint_not_found", "the job has no checkpoint")
		return
	}
	id, sha := j.ID, j.Checkpoint.SHA256
	s.mu.Unlock()
	s.serveFile(w, r, s.st.CheckpointPath(id), sha)
}

// serveFile answers with the file at path and its sha256 header, or 404 when it is gone.
func (s *Server) serveFile(w http.ResponseWriter, r *http.Request, path, sha string) {
	f, err := os.Open(path)
	if err != nil {
		fail(w, http.StatusNotFound, "file_not_found", "the file is no longer on the hub")
		return
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	w.Header().Set("Uli-Sha256", sha)
	http.ServeContent(w, r, "", info.ModTime(), f)
}

func (s *Server) putCheckpoint(w http.ResponseWriter, r *http.Request, ref string) {
	updates, e1 := strconv.Atoi(r.Header.Get("Uli-Updates"))
	micro, e2 := strconv.Atoi(r.Header.Get("Uli-Micro-Steps"))
	secs, e3 := strconv.ParseFloat(r.Header.Get("Uli-Write-Seconds"), 64)
	sha := r.Header.Get("Uli-Sha256")
	if e1 != nil || e2 != nil || e3 != nil || sha == "" || updates < 1 || micro < 0 {
		fail(w, http.StatusBadRequest, "invalid_request", "Uli-Updates, Uli-Micro-Steps, Uli-Write-Seconds and Uli-Sha256 are required")
		return
	}

	s.mu.Lock()
	j := s.find(ref)
	if j == nil {
		s.mu.Unlock()
		notFound(w)
		return
	}
	if j.State != jobs.Training {
		s.mu.Unlock()
		fail(w, http.StatusConflict, "job_finished", "the job is "+string(j.State))
		return
	}
	if j.Checkpoint != nil && updates <= j.Checkpoint.Updates {
		s.mu.Unlock()
		fail(w, http.StatusConflict, "stale_checkpoint", "a checkpoint at or above update "+strconv.Itoa(updates)+" is stored")
		return
	}
	id := j.ID
	s.mu.Unlock()

	// The transfer runs without the lock so heartbeats keep flowing.
	n, err := s.st.WriteCheckpoint(id, r.Body, sha, maxCheckpoint)
	if !s.uploadOK(w, err) {
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if j.State != jobs.Training {
		_ = s.st.DeleteJobFiles(id)
		fail(w, http.StatusConflict, "job_finished", "the job is "+string(j.State))
		return
	}
	j.Checkpoint = &jobs.Checkpoint{Updates: updates, MicroSteps: micro, SHA256: sha, Bytes: n, At: s.now(), WriteSeconds: secs}
	if err := s.st.SaveJob(j); err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	reply(w, http.StatusOK, s.view(j))
}

// uploadOK answers the error of a file upload and reports whether there was none.
func (s *Server) uploadOK(w http.ResponseWriter, err error) bool {
	switch {
	case err == nil:
		return true
	case errors.Is(err, store.ErrChecksum):
		fail(w, http.StatusBadRequest, "checksum_mismatch", "the bytes do not hash to Uli-Sha256")
	case errors.Is(err, store.ErrTooLarge):
		fail(w, http.StatusRequestEntityTooLarge, "too_large", "upload is too large")
	default:
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
	}
	return false
}

func (s *Server) putAdapter(w http.ResponseWriter, r *http.Request, ref string) {
	sha := r.Header.Get("Uli-Sha256")
	if sha == "" {
		fail(w, http.StatusBadRequest, "invalid_request", "Uli-Sha256 is required")
		return
	}
	s.mu.Lock()
	j := s.find(ref)
	if j == nil {
		s.mu.Unlock()
		notFound(w)
		return
	}
	if j.State != jobs.Training {
		s.mu.Unlock()
		fail(w, http.StatusConflict, "job_finished", "the job is "+string(j.State))
		return
	}
	rec := store.AdapterRecord{
		ID: j.Name, Base: j.Base, SHA256: sha, System: j.Dataset.System, Job: j.ID,
		Rank: j.Config.Rank, Scale: j.Config.Scale,
	}
	if n, ok := s.nodes[j.Node]; ok {
		rec.BaseIdentity = n.Beat.BaseIdentity
	}
	s.mu.Unlock()

	if err := s.st.WriteAdapter(rec, r.Body, maxAdapter); !s.uploadOK(w, err) {
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if j.State != jobs.Training {
		if j.State != jobs.Succeeded {
			_ = s.st.DeleteAdapter(rec.ID)
		}
		fail(w, http.StatusConflict, "job_finished", "the job is "+string(j.State))
		return
	}
	if tokens, err := strconv.ParseInt(r.Header.Get("Uli-Tokens"), 10, 64); err == nil && tokens > j.Progress.Tokens {
		j.Progress.Tokens = tokens
	}
	stored, _, _ := s.st.Adapter(rec.ID)
	if err := j.To(jobs.Succeeded, s.now()); err != nil {
		fail(w, http.StatusConflict, "job_finished", err.Error())
		return
	}
	j.Adapter = &jobs.AdapterInfo{ID: rec.ID, Model: j.Base + ":" + rec.ID, SHA256: sha, Bytes: stored.Bytes}
	j.Progress.MicroSteps, j.Progress.Updates = j.Totals.MicroSteps, j.Totals.Updates
	if err := s.st.DeleteJobFiles(j.ID); err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	if err := s.st.SaveJob(j); err != nil {
		fail(w, http.StatusInternalServerError, "internal_error", err.Error())
		return
	}
	s.recordEnded(j)
	reply(w, http.StatusOK, s.view(j))
}

func (s *Server) getAdapter(w http.ResponseWriter, r *http.Request, id string) {
	if jobs.ValidateName(id) != nil {
		fail(w, http.StatusBadRequest, "invalid_name", "not a valid adapter id")
		return
	}
	rec, path, ok := s.st.Adapter(id)
	if !ok {
		fail(w, http.StatusNotFound, "adapter_not_found", "no such adapter")
		return
	}
	h := w.Header()
	h.Set("Uli-Rank", strconv.Itoa(rec.Rank))
	h.Set("Uli-Scale", strconv.FormatFloat(rec.Scale, 'g', -1, 64))
	h.Set("Uli-Base", rec.Base)
	s.serveFile(w, r, path, rec.SHA256)
}
