package api_test

import (
	"bytes"
	"encoding/json"
	"os"
	"reflect"
	"testing"
	"time"

	"uli/hub/jobs"
)

func TestHP4_IdleNodeTakesQueuedJob(t *testing.T) {
	h := newHub(t)
	data := dataset(10)
	j := h.mustCreate("banking77", base, data)
	h.clk.advance(5 * time.Second)

	reply := h.beat("n1", "i1", nil)
	a := reply.Assign
	if a == nil {
		t.Fatal("no assignment")
	}
	if a.ID != j.ID || a.Name != "banking77" || a.Base != base {
		t.Errorf("assignment = %+v", a)
	}
	if a.Config != j.Config {
		t.Errorf("config = %+v, want %+v", a.Config, j.Config)
	}
	if a.Dataset.SHA256 != sum(data) || a.Dataset.Bytes != int64(len(data)) || a.Dataset.Rows != 10 {
		t.Errorf("dataset = %+v", a.Dataset)
	}
	if a.Checkpoint != nil {
		t.Errorf("checkpoint = %+v, want null", a.Checkpoint)
	}
	if len(reply.Cancel) != 0 {
		t.Errorf("cancel = %v, want none", reply.Cancel)
	}
	got := h.job(j.ID)
	if got.State != jobs.Training || got.Node != "n1" || got.Instance != "i1" {
		t.Errorf("job = state %s node %s instance %s", got.State, got.Node, got.Instance)
	}
	if got.StartedAt == nil || !got.StartedAt.Equal(h.clk.now()) {
		t.Errorf("startedAt = %v, want %v", got.StartedAt, h.clk.now())
	}
}

func TestHP5_LossesAreIdempotent(t *testing.T) {
	h := newHub(t)
	j := h.train("banking77", 10)
	const a, b, c, d = 0.5, 0.25, 0.125, 0.0625
	steps := []struct {
		from   int
		values []float64
		want   []float64
	}{
		{1, []float64{a, b}, []float64{a, b}},
		{2, []float64{c, d}, []float64{a, c, d}},
		{2, []float64{}, []float64{a}},
	}
	for i, s := range steps {
		h.beat("n1", "i1", report(j.ID, "training", 4*i, i+1, s.from, s.values...))
		if got := h.job(j.ID).Losses; !reflect.DeepEqual(got, s.want) {
			t.Errorf("step %d: losses = %v, want %v", i+1, got, s.want)
		}
	}
}

func TestHP6_ResumeOnNewInstance(t *testing.T) {
	h := newHub(t)
	j := h.train("banking77", 10)
	h.beat("n1", "i1", report(j.ID, "training", 16, 4, 1, 0.5, 0.4, 0.3, 0.2))
	ck := bytes.Repeat([]byte("ck"), 500)
	wantOK(t, h.putCheckpoint(j.ID, ck, 4, 16, sum(ck)))

	h.clk.advance(30 * time.Second)
	reply := h.beat("n1", "i2", nil)
	if reply.Assign == nil || reply.Assign.ID != j.ID {
		t.Fatalf("job not sent again: %+v", reply.Assign)
	}
	c := reply.Assign.Checkpoint
	if c == nil || c.Updates != 4 || c.MicroSteps != 16 || c.SHA256 != sum(ck) || c.Bytes != int64(len(ck)) {
		t.Fatalf("checkpoint ref = %+v", c)
	}
	got := h.job(j.ID)
	if got.Instance != "i2" || got.Anchor == nil || !got.Anchor.At.Equal(h.clk.now()) {
		t.Errorf("instance %q anchor %+v, want i2 anchored now", got.Instance, got.Anchor)
	}
	if len(got.Resumes) != 0 {
		t.Errorf("resumes = %v before the new instance reports", got.Resumes)
	}

	h.beat("n1", "i2", report(j.ID, "training", 20, 5, 5, 0.1))
	got = h.job(j.ID)
	if len(got.Resumes) != 1 || got.Resumes[0].FromUpdates != 4 {
		t.Errorf("resumes = %+v, want one from update 4", got.Resumes)
	}
	if !reflect.DeepEqual(got.Losses, []float64{0.5, 0.4, 0.3, 0.2, 0.1}) {
		t.Errorf("losses = %v", got.Losses)
	}
}

func TestHP7_SameInstanceIsNotAResume(t *testing.T) {
	h := newHub(t)
	j := h.train("banking77", 10)
	reply := h.beat("n1", "i1", nil)
	if reply.Assign == nil || reply.Assign.ID != j.ID || reply.Assign.Checkpoint != nil {
		t.Fatalf("job not sent again: %+v", reply.Assign)
	}
	h.beat("n1", "i1", report(j.ID, "training", 4, 1, 1, 0.5))
	if got := h.job(j.ID); len(got.Resumes) != 0 {
		t.Errorf("resumes = %+v, want none", got.Resumes)
	}
}

func TestHP8_Cancel(t *testing.T) {
	t.Run("queued", func(t *testing.T) {
		h := newHub(t)
		j := h.mustCreate("queued-one", "other-base", dataset(4))
		r := h.do("POST", "/v1/jobs/"+j.ID+"/cancel", nil, nil)
		wantOK(t, r)
		got := h.job(j.ID)
		if got.State != jobs.Cancelled || !got.DataDeleted || got.EndedAt == nil {
			t.Errorf("job = state %s dataDeleted %v endedAt %v", got.State, got.DataDeleted, got.EndedAt)
		}
		if _, err := os.Stat(h.st.DatasetPath(j.ID)); !os.IsNotExist(err) {
			t.Errorf("dataset still on disk: %v", err)
		}
	})
	t.Run("training", func(t *testing.T) {
		h := newHub(t)
		j := h.train("banking77", 10)
		h.beat("n1", "i1", report(j.ID, "training", 4, 1, 1, 0.5))
		r := h.do("POST", "/v1/jobs/banking77/cancel", nil, nil)
		wantOK(t, r)
		var rec jobs.Job
		_ = json.Unmarshal(r.body, &rec)
		if rec.State != jobs.Cancelled {
			t.Errorf("answer state = %s", rec.State)
		}
		if h.job(j.ID).DataDeleted {
			t.Error("dataDeleted is true before the node confirms")
		}
		reply := h.beat("n1", "i1", report(j.ID, "training", 8, 2, 1, 0.5, 0.4))
		if !reflect.DeepEqual(reply.Cancel, []string{j.ID}) {
			t.Errorf("cancel = %v, want [%s]", reply.Cancel, j.ID)
		}
		done := report(j.ID, "ended", 8, 2, 1, 0.5, 0.4)
		done.Outcome = "cancelled"
		done.DataDeleted = true
		h.beat("n1", "i1", done)
		got := h.job(j.ID)
		if got.State != jobs.Cancelled || !got.DataDeleted {
			t.Errorf("job = state %s dataDeleted %v", got.State, got.DataDeleted)
		}
	})
	t.Run("succeeded", func(t *testing.T) {
		h := newHub(t)
		j := h.train("banking77", 10)
		h.succeed(j.ID, []byte("adapter"))
		wantError(t, h.do("POST", "/v1/jobs/"+j.ID+"/cancel", nil, nil), 409, "job_finished")
		if got := h.job(j.ID); got.State != jobs.Succeeded {
			t.Errorf("state = %s", got.State)
		}
	})
}

func TestHP9_Checkpoints(t *testing.T) {
	h := newHub(t)
	j := h.train("banking77", 10)
	queued := h.mustCreate("queued-one", "other-base", dataset(4))
	ck := bytes.Repeat([]byte("checkpoint"), 100)

	wantOK(t, h.putCheckpoint(j.ID, ck, 25, 100, sum(ck)))
	c := h.job(j.ID).Checkpoint
	if c == nil || c.Updates != 25 || c.MicroSteps != 100 || c.WriteSeconds != 0.2 || c.SHA256 != sum(ck) || c.Bytes != int64(len(ck)) {
		t.Fatalf("checkpoint = %+v", c)
	}

	wantError(t, h.putCheckpoint(j.ID, ck, 25, 100, sum(ck)), 409, "stale_checkpoint")
	other := bytes.Repeat([]byte("other"), 100)
	wantError(t, h.putCheckpoint(j.ID, other, 50, 200, sum(ck)), 400, "checksum_mismatch")
	wantError(t, h.putCheckpoint(queued.ID, ck, 25, 100, sum(ck)), 409, "job_finished")

	if c := h.job(j.ID).Checkpoint; c == nil || c.Updates != 25 {
		t.Errorf("checkpoint after refusals = %+v", c)
	}
	r := h.do("GET", "/v1/jobs/"+j.ID+"/checkpoint", nil, nil)
	wantOK(t, r)
	if !bytes.Equal(r.body, ck) {
		t.Error("downloaded checkpoint differs from the uploaded one")
	}
}

func TestHP10_AdapterUpload(t *testing.T) {
	h := newHub(t)
	j := h.train("banking77", 10)
	ck := []byte("checkpoint")
	wantOK(t, h.putCheckpoint(j.ID, ck, 4, 16, sum(ck)))
	h.clk.advance(time.Hour)
	adapter := bytes.Repeat([]byte("adapter"), 300)

	wantOK(t, h.putAdapter(j.ID, adapter, sum(adapter)))
	got := h.job(j.ID)
	if got.State != jobs.Succeeded {
		t.Fatalf("state = %s", got.State)
	}
	if got.EndedAt == nil || !got.EndedAt.Equal(h.clk.now()) {
		t.Errorf("endedAt = %v, want %v", got.EndedAt, h.clk.now())
	}
	if got.Adapter == nil || got.Adapter.ID != "banking77" || got.Adapter.Model != base+":banking77" ||
		got.Adapter.SHA256 != sum(adapter) || got.Adapter.Bytes != int64(len(adapter)) {
		t.Errorf("adapter = %+v", got.Adapter)
	}
	if got.Progress.MicroSteps != got.Totals.MicroSteps || got.Progress.Updates != got.Totals.Updates {
		t.Errorf("progress %+v, want totals %+v", got.Progress, got.Totals)
	}
	for _, p := range []string{h.st.DatasetPath(j.ID), h.st.CheckpointPath(j.ID)} {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Errorf("%s still exists: %v", p, err)
		}
	}

	r := h.do("GET", "/v1/adapters/banking77", nil, nil)
	wantOK(t, r)
	if !bytes.Equal(r.body, adapter) {
		t.Error("adapter bytes differ")
	}
	for k, want := range map[string]string{
		"Uli-Sha256": sum(adapter), "Uli-Rank": "8", "Uli-Scale": "10", "Uli-Base": base,
	} {
		if got := r.header.Get(k); got != want {
			t.Errorf("%s = %q, want %q", k, got, want)
		}
	}
}

func TestHP11_NodeReportsFailure(t *testing.T) {
	h := newHub(t)
	j := h.train("banking77", 10)
	failed := report(j.ID, "ended", 4, 1, 1, 0.5)
	failed.Outcome = "failed"
	failed.Error = "x"
	failed.DataDeleted = true
	h.beat("n1", "i1", failed)
	got := h.job(j.ID)
	if got.State != jobs.Failed || got.Error != "x" {
		t.Errorf("job = state %s error %q", got.State, got.Error)
	}
	if _, err := os.Stat(h.st.DatasetPath(j.ID)); !os.IsNotExist(err) {
		t.Errorf("dataset still on disk: %v", err)
	}
}

func TestHP12_HubRestart(t *testing.T) {
	h1 := newHub(t)
	j := h1.train("banking77", 10)
	h1.beat("n1", "i1", report(j.ID, "training", 12, 3, 1, 0.5, 0.25, 0.125))

	h2 := openHub(t, h1.dir, h1.clk)
	r := h2.do("GET", "/v1/nodes", nil, nil)
	wantOK(t, r)
	var nodes []map[string]any
	if err := json.Unmarshal(r.body, &nodes); err != nil {
		t.Fatalf("nodes %q: %v", r.body, err)
	}
	if len(nodes) != 0 {
		t.Errorf("nodes = %v, want none before a heartbeat", nodes)
	}

	reply := h2.beat("n1", "i1", report(j.ID, "training", 16, 4, 1, 0.5, 0.25, 0.125, 0.0625))
	if reply.Assign != nil {
		t.Errorf("assign = %+v, want none", reply.Assign)
	}
	got := h2.job(j.ID)
	if got.State != jobs.Training || got.Node != "n1" || got.Progress.Updates != 4 {
		t.Errorf("job = state %s node %s updates %d", got.State, got.Node, got.Progress.Updates)
	}
	if len(got.Resumes) != 0 {
		t.Errorf("resumes = %+v, want none", got.Resumes)
	}
	r = h2.do("GET", "/v1/nodes", nil, nil)
	wantOK(t, r)
	nodes = nil
	_ = json.Unmarshal(r.body, &nodes)
	if len(nodes) != 1 {
		t.Errorf("nodes = %s, want the one that sent a heartbeat", r.body)
	}
}
