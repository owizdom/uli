package api_test

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"uli/hub/api"
	"uli/hub/jobs"
	"uli/hub/store"
)

// Tests TK1 to TK8 of design 0008. TK9 is the existing suite passing unchanged with the operator key.

type tkHub struct {
	t   *testing.T
	dir string
	ts  *httptest.Server
	clk *a9Clock
}

func newTKHub(t *testing.T) *tkHub {
	t.Helper()
	h := &tkHub{t: t, dir: filepath.Join(t.TempDir(), "hub"), clk: &a9Clock{t: time.Date(2026, 11, 2, 12, 0, 0, 0, time.UTC)}}
	h.open()
	return h
}

// open starts a hub over h.dir, closing any earlier one first, so it models a restart.
func (h *tkHub) open() {
	h.t.Helper()
	if h.ts != nil {
		h.ts.Close()
	}
	st, err := store.Open(h.dir)
	if err != nil {
		h.t.Fatalf("store.Open: %v", err)
	}
	h.ts = httptest.NewServer(api.New(st, apiKey, h.clk.Now, http.DefaultClient))
	h.t.Cleanup(h.ts.Close)
}

func (h *tkHub) tester(name string) string {
	h.t.Helper()
	k, err := api.AddTester(h.dir, name)
	if err != nil || k == "" {
		h.t.Fatalf("AddTester(%s) = %q, %v", name, k, err)
	}
	return k
}

func (h *tkHub) do(key, method, path string, body []byte, hdr map[string]string) (int, []byte) {
	h.t.Helper()
	req, err := http.NewRequest(method, h.ts.URL+path, bytes.NewReader(body))
	if err != nil {
		h.t.Fatal(err)
	}
	req.Header.Set("Authorization", "Bearer "+key)
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		h.t.Fatalf("%s %s: %v", method, path, err)
	}
	defer res.Body.Close()
	var buf bytes.Buffer
	_, _ = buf.ReadFrom(res.Body)
	return res.StatusCode, buf.Bytes()
}

func (h *tkHub) create(key, name string) jobs.Job {
	h.t.Helper()
	status, body := h.do(key, "POST", "/v1/jobs?name="+name+"&base=qwen", a9Dataset(8, ""), nil)
	if status != 201 {
		h.t.Fatalf("create %s: status %d body %s", name, status, body)
	}
	var j jobs.Job
	if err := json.Unmarshal(body, &j); err != nil {
		h.t.Fatal(err)
	}
	return j
}

func (h *tkHub) jobNames(key string) []string {
	h.t.Helper()
	status, body := h.do(key, "GET", "/v1/jobs", nil, nil)
	if status != 200 {
		h.t.Fatalf("list jobs: %d %s", status, body)
	}
	var js []jobs.Job
	if err := json.Unmarshal(body, &js); err != nil {
		h.t.Fatalf("list jobs %q: %v", body, err)
	}
	out := []string{}
	for _, j := range js {
		out = append(out, j.Name)
	}
	return out
}

func wantNames(t *testing.T, who string, got []string, want ...string) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s sees %v, want %v", who, got, want)
	}
	seen := map[string]bool{}
	for _, g := range got {
		seen[g] = true
	}
	for _, w := range want {
		if !seen[w] {
			t.Fatalf("%s sees %v, want %v", who, got, want)
		}
	}
}

func tkCode(t *testing.T, status int, body []byte, wantStatus int, wantCode string) {
	t.Helper()
	if status != wantStatus {
		t.Fatalf("status %d (%s), want %d %s", status, body, wantStatus, wantCode)
	}
	if wantCode == "" {
		return
	}
	if got := a9ErrCode(body); got != wantCode {
		t.Fatalf("error code %q (%s), want %q", got, body, wantCode)
	}
}

func TestTK1(t *testing.T) {
	h := newTKHub(t)
	ka := h.tester("alice")
	j := h.create(ka, "banking")
	if j.Owner != "alice" {
		t.Fatalf("owner on create = %q, want alice", j.Owner)
	}
	op := h.create(apiKey, "opjob")
	if op.Owner != "" {
		t.Fatalf("operator job owner = %q, want empty", op.Owner)
	}
	h.open()
	status, body := h.do(ka, "GET", "/v1/jobs/banking", nil, nil)
	if status != 200 {
		t.Fatalf("get after restart: %d %s", status, body)
	}
	var got jobs.Job
	if err := json.Unmarshal(body, &got); err != nil {
		t.Fatal(err)
	}
	if got.Owner != "alice" {
		t.Fatalf("owner after restart = %q, want alice", got.Owner)
	}
	if !bytes.Contains(body, []byte(`"owner":"alice"`)) {
		t.Fatalf("job JSON has no owner field: %s", body)
	}
}

func TestTK2(t *testing.T) {
	h := newTKHub(t)
	ka, kb := h.tester("alice"), h.tester("bob")
	h.create(ka, "a-one")
	h.create(ka, "a-two")
	h.create(kb, "b-one")
	h.create(apiKey, "op-one")
	wantNames(t, "alice", h.jobNames(ka), "a-one", "a-two")
	wantNames(t, "bob", h.jobNames(kb), "b-one")
	wantNames(t, "operator", h.jobNames(apiKey), "a-one", "a-two", "b-one", "op-one")
}

func TestTK3(t *testing.T) {
	h := newTKHub(t)
	ka, kb := h.tester("alice"), h.tester("bob")
	j := h.create(ka, "a-job")
	evalBody, _ := json.Marshal(map[string]any{"model": "qwen", "correct": 1, "total": 2})
	for _, ref := range []string{"a-job", j.ID} {
		routes := []struct {
			name, method, path string
			body               []byte
		}{
			{"get", "GET", "/v1/jobs/" + ref, nil},
			{"cancel", "POST", "/v1/jobs/" + ref + "/cancel", nil},
			{"eval record", "POST", "/v1/jobs/" + ref + "/eval", evalBody},
			{"dataset", "GET", "/v1/jobs/" + ref + "/dataset", nil},
		}
		for _, r := range routes {
			status, body := h.do(kb, r.method, r.path, r.body, map[string]string{"Content-Type": "application/json"})
			t.Run(r.name+"/"+ref, func(t *testing.T) { tkCode(t, status, body, 404, "job_not_found") })
		}
	}
	// The owner and the operator still reach it, and bob's attempts changed nothing.
	if status, body := h.do(ka, "GET", "/v1/jobs/a-job", nil, nil); status != 200 {
		t.Fatalf("owner get: %d %s", status, body)
	}
	if status, body := h.do(apiKey, "GET", "/v1/jobs/a-job", nil, nil); status != 200 {
		t.Fatalf("operator get: %d %s", status, body)
	}
	var got jobs.Job
	_, body := h.do(ka, "GET", "/v1/jobs/a-job", nil, nil)
	_ = json.Unmarshal(body, &got)
	if got.State == jobs.Cancelled || got.Eval.Base != nil || got.Eval.Adapter != nil {
		t.Fatalf("a refused request changed the job: %s", body)
	}
}

func TestTK4(t *testing.T) {
	h := newTKHub(t)
	ka, kb := h.tester("alice"), h.tester("bob")
	node := newFakeNode(t, "n1")
	j := h.create(ka, "a-adapter")
	hb, _ := json.Marshal(beat("n1", "qwen", node.srv.URL, 0))
	status, body := h.do(apiKey, "POST", "/v1/nodes/n1/heartbeat", hb, nil)
	if status != 200 {
		t.Fatalf("heartbeat: %d %s", status, body)
	}
	var reply struct {
		Assign *struct {
			ID string `json:"id"`
		} `json:"assign"`
	}
	if err := json.Unmarshal(body, &reply); err != nil || reply.Assign == nil || reply.Assign.ID != j.ID {
		t.Fatalf("job not assigned to the node: %s", body)
	}
	data := []byte("adapter-bytes")
	if status, body := h.do(apiKey, "PUT", "/v1/jobs/"+j.ID+"/adapter", data, map[string]string{"Uli-Sha256": a9Sum(data)}); status != 200 {
		t.Fatalf("put adapter: %d %s", status, body)
	}
	json := map[string]string{"Content-Type": "application/json"}
	model := "qwen:" + j.Name

	status, body = h.do(kb, "POST", "/v1/chat/completions", chatBody(model), json)
	tkCode(t, status, body, 404, "adapter_not_found")
	if node.count() != 0 {
		t.Fatalf("bob's chat reached the node")
	}
	status, body = h.do(ka, "POST", "/v1/chat/completions", chatBody(model), json)
	if status != 200 || answeredBy(t, body) != "n1" {
		t.Fatalf("alice chat with own adapter: %d %s", status, body)
	}
	for who, k := range map[string]string{"alice": ka, "bob": kb} {
		status, body = h.do(k, "POST", "/v1/chat/completions", chatBody("qwen"), json)
		if status != 200 || answeredBy(t, body) != "n1" {
			t.Fatalf("%s chat with the bare base: %d %s", who, status, body)
		}
	}
}

func TestTK5(t *testing.T) {
	h := newTKHub(t)
	ka := h.tester("alice")
	j := h.create(ka, "a-job")
	hb, _ := json.Marshal(beat("n1", "qwen", "http://127.0.0.1:1", 0))
	routes := []struct {
		name, method, path string
		body               []byte
	}{
		{"heartbeat", "POST", "/v1/nodes/n1/heartbeat", hb},
		{"dataset", "GET", "/v1/jobs/" + j.ID + "/dataset", nil},
		{"checkpoint get", "GET", "/v1/jobs/" + j.ID + "/checkpoint", nil},
		{"checkpoint put", "PUT", "/v1/jobs/" + j.ID + "/checkpoint", []byte("x")},
		{"adapter upload", "PUT", "/v1/jobs/" + j.ID + "/adapter", []byte("x")},
	}
	for _, r := range routes {
		t.Run(r.name, func(t *testing.T) {
			status, body := h.do(ka, r.method, r.path, r.body, map[string]string{"Uli-Sha256": a9Sum([]byte("x"))})
			tkCode(t, status, body, 404, "")
		})
	}
	// The heartbeat refused above must not have registered a node.
	status, body := h.do(apiKey, "GET", "/v1/nodes", nil, nil)
	if status != 200 || string(bytes.TrimSpace(body)) != "[]" {
		t.Fatalf("nodes after a refused tester heartbeat: %d %s", status, body)
	}
}

// TK5: the adapter download is the operator's. A succeeded job's adapter is stored under the job name, so the tester asks by name.
func TestTK5AdapterByName(t *testing.T) {
	h := newTKHub(t)
	ka := h.tester("alice")
	j := h.create(ka, "a-job")
	if r := h.beat(beat("n1", "qwen", "http://127.0.0.1:1", 0)); r.Assign == nil || r.Assign.ID != j.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, j.ID)
	}
	h.upload(j.ID, "a-job")
	if got := h.jobView("a-job"); got["state"] != "succeeded" {
		t.Fatalf("job state %v, want succeeded", got["state"])
	}
	if status, body := h.do(apiKey, "GET", "/v1/adapters/a-job", nil, nil); status != 200 {
		t.Fatalf("operator download by name: %d %s, the adapter must exist for this test to mean anything", status, body)
	}
	status, body := h.do(ka, "GET", "/v1/adapters/a-job", nil, nil)
	tkCode(t, status, body, 404, "not_found")
	kb := h.tester("bob")
	status, body = h.do(kb, "GET", "/v1/adapters/a-job", nil, nil)
	tkCode(t, status, body, 404, "not_found")
}

// TK12: a tester cannot tell another owner's adapter from a missing one, whatever its job's state, and cannot use the operator's.
func TestTK12(t *testing.T) {
	h := newTKHub(t)
	ka, kb := h.tester("alice"), h.tester("bob")
	node := newUsageNode(t, "the answer")
	hdr := map[string]string{"Content-Type": "application/json"}

	// (a) an operator-owned succeeded adapter
	op := h.create(apiKey, "op-ad")
	if r := h.beat(beat("n1", "qwen", node.srv.URL, 0)); r.Assign == nil || r.Assign.ID != op.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, op.ID)
	}
	h.upload(op.ID, "op-ad")
	if status, body := h.do(apiKey, "POST", "/v1/chat/completions", chatBody("qwen:op-ad"), hdr); status != 200 {
		t.Fatalf("operator chat with its adapter: %d %s", status, body)
	}
	status, body := h.do(ka, "POST", "/v1/chat/completions", chatBody("qwen:op-ad"), hdr)
	tkCode(t, status, body, 404, "adapter_not_found")

	// (b) another tester's adapter whose job is training, then one whose job is queued
	h.clk.Advance(time.Second)
	training := h.create(kb, "b-training")
	if r := h.beat(beat("n1", "qwen", node.srv.URL, 0)); r.Assign == nil || r.Assign.ID != training.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, training.ID)
	}
	h.clk.Advance(time.Second)
	h.create(kb, "b-queued")
	for _, name := range []string{"b-training", "b-queued"} {
		if got := h.jobView(name)["state"]; got != "training" && got != "queued" {
			t.Fatalf("job %s state %v, want training or queued", name, got)
		}
		status, body = h.do(kb, "POST", "/v1/chat/completions", chatBody("qwen:"+name), hdr)
		tkCode(t, status, body, 409, "adapter_training") // the owner is told the truth
		status, body = h.do(ka, "POST", "/v1/chat/completions", chatBody("qwen:"+name), hdr)
		tkCode(t, status, body, 404, "adapter_not_found")
	}
}

func TestTK6(t *testing.T) {
	h := newTKHub(t)
	// A key added after the hub started works on the next request.
	ka := h.tester("alice")
	if status, body := h.do(ka, "GET", "/v1/jobs", nil, nil); status != 200 {
		t.Fatalf("added key: %d %s", status, body)
	}
	kb := h.tester("bob")
	if status, body := h.do(kb, "GET", "/v1/jobs", nil, nil); status != 200 {
		t.Fatalf("second added key: %d %s", status, body)
	}
	if err := api.RevokeTester(h.dir, "alice"); err != nil {
		t.Fatalf("RevokeTester: %v", err)
	}
	status, body := h.do(ka, "GET", "/v1/jobs", nil, nil)
	tkCode(t, status, body, 401, "unauthorized")
	if status, body := h.do(kb, "GET", "/v1/jobs", nil, nil); status != 200 {
		t.Fatalf("other key after a revoke: %d %s", status, body)
	}
	if status, body := h.do(apiKey, "GET", "/v1/jobs", nil, nil); status != 200 {
		t.Fatalf("operator key after a revoke: %d %s", status, body)
	}
	status, body = h.do("not-a-key", "GET", "/v1/jobs", nil, nil)
	tkCode(t, status, body, 401, "unauthorized")
}

func TestTK8(t *testing.T) {
	h := newTKHub(t)
	ka := h.tester("alice")
	j := h.create(apiKey, "op-job")
	hb, _ := json.Marshal(beat("n1", "qwen", "http://127.0.0.1:1", 0))
	if status, body := h.do(apiKey, "POST", "/v1/nodes/n1/heartbeat", hb, nil); status != 200 {
		t.Fatalf("heartbeat: %d %s", status, body)
	}
	// The node reports the job it holds, so the operator view carries its id.
	var b map[string]any
	_ = json.Unmarshal(hb, &b)
	b["job"] = map[string]any{"id": j.ID, "phase": "training"}
	hb2, _ := json.Marshal(b)
	if status, body := h.do(apiKey, "POST", "/v1/nodes/n1/heartbeat", hb2, nil); status != 200 {
		t.Fatalf("heartbeat with job: %d %s", status, body)
	}
	_, opBody := h.do(apiKey, "GET", "/v1/nodes", nil, nil)
	if !bytes.Contains(opBody, []byte(j.ID)) {
		t.Fatalf("operator view does not show the job, the test is not exercising it: %s", opBody)
	}
	status, body := h.do(ka, "GET", "/v1/nodes", nil, nil)
	if status != 200 {
		t.Fatalf("tester list nodes: %d %s", status, body)
	}
	if bytes.Contains(body, []byte("current_job")) || bytes.Contains(body, []byte(j.ID)) {
		t.Fatalf("tester sees the current job: %s", body)
	}
	if !bytes.Contains(body, []byte(`"n1"`)) {
		t.Fatalf("tester no longer sees the node: %s", body)
	}
}

func TestTK10(t *testing.T) {
	h := newTKHub(t)
	old := h.tester("alice")
	h.create(old, "a-job")
	if _, err := api.AddTester(h.dir, "alice"); err == nil {
		t.Fatalf("AddTester on an active name was accepted")
	}
	if err := api.RevokeTester(h.dir, "alice"); err != nil {
		t.Fatalf("RevokeTester: %v", err)
	}
	fresh := h.tester("alice")
	if fresh == old {
		t.Fatalf("re-issued key equals the old key")
	}
	wantNames(t, "alice, new key", h.jobNames(fresh), "a-job")
	status, body := h.do(old, "GET", "/v1/jobs", nil, nil)
	tkCode(t, status, body, 401, "unauthorized")
	if _, err := api.AddTester(h.dir, "alice"); err == nil {
		t.Fatalf("AddTester on the re-issued active name was accepted")
	}
	ts, err := api.ListTesters(h.dir)
	if err != nil || len(ts) != 1 || ts[0].Revoked {
		t.Fatalf("ListTesters = %+v, %v; want one active alice", ts, err)
	}
}

func TestTK11(t *testing.T) {
	h := newTKHub(t)
	ka := h.tester("alice")
	kb := h.tester("bob")
	h.create(ka, "alice-ad")
	h.create(kb, "bob-ad")
	hb := beat("n1", "qwen", "http://127.0.0.1:1", 0, "alice-ad", "bob-ad", "ghost")
	hb.Adapters.Resident = []string{"alice-ad", "bob-ad", "ghost"}
	raw, _ := json.Marshal(hb)
	if status, body := h.do(apiKey, "POST", "/v1/nodes/n1/heartbeat", raw, nil); status != 200 {
		t.Fatalf("heartbeat: %d %s", status, body)
	}
	adapters := func(key string) (stored, resident []string) {
		status, body := h.do(key, "GET", "/v1/nodes", nil, nil)
		if status != 200 {
			t.Fatalf("list nodes: %d %s", status, body)
		}
		var ns []struct {
			Beat struct {
				Adapters struct{ Stored, Resident []string } `json:"adapters"`
			} `json:"beat"`
		}
		if err := json.Unmarshal(body, &ns); err != nil || len(ns) != 1 {
			t.Fatalf("decode %s: %v", body, err)
		}
		return ns[0].Beat.Adapters.Stored, ns[0].Beat.Adapters.Resident
	}
	s, r := adapters(kb)
	wantNames(t, "bob stored", s, "bob-ad")
	wantNames(t, "bob resident", r, "bob-ad")
	s, r = adapters(apiKey)
	wantNames(t, "operator stored", s, "alice-ad", "bob-ad", "ghost")
	wantNames(t, "operator resident", r, "alice-ad", "bob-ad", "ghost")
}
