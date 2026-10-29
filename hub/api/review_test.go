package api_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"uli/hub/api"
	"uli/hub/jobs"
	"uli/hub/store"
	"uli/hub/wire"
)

const revKey = "k"

func revDo(t *testing.T, h http.Handler, method, path string, body io.Reader, hdr map[string]string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, body)
	req.Header.Set("Authorization", "Bearer "+revKey)
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

const revRow = `{"messages":[{"role":"system","content":"S"},{"role":"user","content":"hello"},{"role":"assistant","content":"x"}]}` + "\n"

func revBeat(job *wire.NodeJob) []byte {
	b, _ := json.Marshal(wire.Heartbeat{Node: "n", Instance: "i1", URL: "http://127.0.0.1:1", Base: "qwen", Job: job})
	return b
}

func revSetup(t *testing.T) (http.Handler, string) {
	st, err := store.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	s := api.New(st, revKey, time.Now, http.DefaultClient)
	r := revDo(t, s, "POST", "/v1/jobs?name=t&base=qwen&epochs=1", bytes.NewBufferString(revRow+revRow+revRow+revRow+revRow+revRow+revRow+revRow), nil)
	if r.Code != 201 {
		t.Fatal(r.Body.String())
	}
	var j jobs.Job
	json.Unmarshal(r.Body.Bytes(), &j)
	r = revDo(t, s, "POST", "/v1/nodes/n/heartbeat", bytes.NewReader(revBeat(nil)), nil)
	if r.Code != 200 {
		t.Fatal(r.Body.String())
	}
	return s, j.ID
}

func revGetjob(t *testing.T, s http.Handler, id string) jobs.Job {
	var j jobs.Job
	json.Unmarshal(revDo(t, s, "GET", "/v1/jobs/"+id, nil, nil).Body.Bytes(), &j)
	return j
}

// Final losses carried by the ended/succeeded report are dropped.
func TestFinalLossesDropped(t *testing.T) {
	s, id := revSetup(t)
	revDo(t, s, "POST", "/v1/nodes/n/heartbeat", bytes.NewReader(revBeat(&wire.NodeJob{ID: id, Phase: "training", Updates: 1, MicroSteps: 4, Losses: wire.Losses{From: 1, Values: []float64{1}}})), nil)
	ad := []byte("adapter")
	sum := sha256.Sum256(ad)
	r := revDo(t, s, "PUT", "/v1/jobs/"+id+"/adapter", bytes.NewReader(ad), map[string]string{"Uli-Sha256": hex.EncodeToString(sum[:])})
	if r.Code != 200 {
		t.Fatal(r.Body.String())
	}
	revDo(t, s, "POST", "/v1/nodes/n/heartbeat", bytes.NewReader(revBeat(&wire.NodeJob{ID: id, Phase: "ended", Outcome: "succeeded", DataDeleted: true, Updates: 2, MicroSteps: 8, Losses: wire.Losses{From: 1, Values: []float64{1, 0.5}}})), nil)
	j := revGetjob(t, s, id)
	t.Logf("state=%s totals.updates=%d progress.updates=%d losses=%v dataDeleted=%v", j.State, j.Totals.Updates, j.Progress.Updates, j.Losses, j.DataDeleted)
	if len(j.Losses) != j.Totals.Updates {
		t.Errorf("succeeded job has %d losses, totals.updates %d", len(j.Losses), j.Totals.Updates)
	}
}

// A cancel that lands while the adapter upload streams leaves the adapter reachable.
func TestCancelDuringAdapterUpload(t *testing.T) {
	s, id := revSetup(t)
	ad := bytes.Repeat([]byte("a"), 1<<16)
	sum := sha256.Sum256(ad)
	pr, pw := io.Pipe()
	done := make(chan *httptest.ResponseRecorder)
	go func() {
		done <- revDo(t, s, "PUT", "/v1/jobs/"+id+"/adapter", pr, map[string]string{"Uli-Sha256": hex.EncodeToString(sum[:])})
	}()
	pw.Write(ad[:100])
	c := revDo(t, s, "POST", "/v1/jobs/"+id+"/cancel", nil, nil)
	pw.Write(ad[100:])
	pw.Close()
	up := <-done
	t.Logf("cancel=%d upload=%d %s", c.Code, up.Code, up.Body.String())
	g := revDo(t, s, "GET", "/v1/adapters/t", nil, nil)
	ch := revDo(t, s, "POST", "/v1/chat/completions", bytes.NewBufferString(`{"model":"qwen:t","messages":[{"role":"user","content":"hi"}]}`), nil)
	t.Logf("job state=%s; GET adapter=%d; chat qwen:t=%d %s", revGetjob(t, s, id).State, g.Code, ch.Code, ch.Body.String())
	if g.Code == 200 {
		t.Errorf("adapter of a cancelled job is served")
	}
}

// A retried adapter PUT that overlaps the first one deletes the succeeded job's adapter.
func TestOverlappingAdapterRetry(t *testing.T) {
	s, id := revSetup(t)
	ad := bytes.Repeat([]byte("a"), 1<<16)
	sum := sha256.Sum256(ad)
	h := map[string]string{"Uli-Sha256": hex.EncodeToString(sum[:])}
	pr, pw := io.Pipe()
	done := make(chan *httptest.ResponseRecorder)
	go func() { done <- revDo(t, s, "PUT", "/v1/jobs/"+id+"/adapter", pr, h) }()
	pw.Write(ad[:100]) // first attempt stalls mid-body (client timed out, will retry)
	second := revDo(t, s, "PUT", "/v1/jobs/"+id+"/adapter", bytes.NewReader(ad), h)
	pw.Write(ad[100:])
	pw.Close()
	first := <-done
	g := revDo(t, s, "GET", "/v1/adapters/t", nil, nil)
	j := revGetjob(t, s, id)
	t.Logf("retry=%d first=%d state=%s adapter=%v GET adapter=%d", second.Code, first.Code, j.State, j.Adapter != nil, g.Code)
	if j.State == "succeeded" && g.Code != 200 {
		t.Errorf("succeeded job's adapter is gone")
	}
}
