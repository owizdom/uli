package api_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"uli/hub/api"
	"uli/hub/jobs"
	"uli/hub/store"
	"uli/hub/wire"
)

const apiKey = "test-key"

type a9Clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *a9Clock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *a9Clock) Advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

type env struct {
	t   *testing.T
	ts  *httptest.Server
	clk *a9Clock
	st  *store.Store
}

func newEnv(t *testing.T) *env {
	t.Helper()
	st, err := store.Open(filepath.Join(t.TempDir(), "hub"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	clk := &a9Clock{t: time.Date(2026, 10, 30, 12, 0, 0, 0, time.UTC)}
	ts := httptest.NewServer(api.New(st, apiKey, clk.Now, http.DefaultClient))
	t.Cleanup(ts.Close)
	return &env{t: t, ts: ts, clk: clk, st: st}
}

func (e *env) do(method, path string, body []byte, hdr map[string]string) (int, http.Header, []byte) {
	e.t.Helper()
	req, err := http.NewRequest(method, e.ts.URL+path, bytes.NewReader(body))
	if err != nil {
		e.t.Fatalf("request: %v", err)
	}
	req.Header.Set("Authorization", "Bearer "+apiKey)
	for k, v := range hdr {
		if v == "" {
			req.Header.Del(k)
		} else {
			req.Header.Set(k, v)
		}
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		e.t.Fatalf("%s %s: %v", method, path, err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, resp.Header, b
}

func a9ErrCode(b []byte) string {
	var v struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	_ = json.Unmarshal(b, &v)
	return v.Error.Code
}

func a9Dataset(rows int, system string) []byte {
	var sb strings.Builder
	for i := 0; i < rows; i++ {
		msgs := []map[string]string{}
		if system != "" {
			msgs = append(msgs, map[string]string{"role": "system", "content": system})
		}
		msgs = append(msgs,
			map[string]string{"role": "user", "content": fmt.Sprintf("question %d", i)},
			map[string]string{"role": "assistant", "content": fmt.Sprintf("label_%d", i%3)})
		b, _ := json.Marshal(map[string]any{"messages": msgs})
		sb.Write(b)
		sb.WriteByte('\n')
	}
	return []byte(sb.String())
}

func a9Sum(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func (e *env) createJob(name, base, system string) jobs.Job {
	e.t.Helper()
	status, _, body := e.do("POST", "/v1/jobs?name="+name+"&base="+base, a9Dataset(8, system), nil)
	if status != 201 {
		e.t.Fatalf("create job %s: status %d body %s", name, status, body)
	}
	var j jobs.Job
	if err := json.Unmarshal(body, &j); err != nil {
		e.t.Fatalf("decode job: %v", err)
	}
	return j
}

func (e *env) getJob(ref string) jobs.Job {
	e.t.Helper()
	status, _, body := e.do("GET", "/v1/jobs/"+ref, nil, nil)
	if status != 200 {
		e.t.Fatalf("get job %s: status %d body %s", ref, status, body)
	}
	var j jobs.Job
	if err := json.Unmarshal(body, &j); err != nil {
		e.t.Fatalf("decode job: %v", err)
	}
	return j
}

func beat(id, base, url string, depth int, stored ...string) wire.Heartbeat {
	return wire.Heartbeat{
		Node: id, Instance: id + "-instance", URL: url, Base: base,
		BaseIdentity: wire.BaseIdentity{Artifact: "art-" + base, Revision: "rev1", WeightHash: "wh-" + base},
		Adapters:     wire.Adapters{Stored: append([]string{}, stored...), Resident: []string{}, MaxResident: 5},
		QueueDepth:   depth,
		Load:         wire.Load{RequestsPerMinute: 12, TrainingShare: 0.5, LongestPieceSeconds: 0.15},
	}
}

func (e *env) heartbeat(hb wire.Heartbeat) wire.HeartbeatReply {
	e.t.Helper()
	b, _ := json.Marshal(hb)
	status, _, body := e.do("POST", "/v1/nodes/"+hb.Node+"/heartbeat", b, nil)
	if status != 200 {
		e.t.Fatalf("heartbeat %s: status %d body %s", hb.Node, status, body)
	}
	var r wire.HeartbeatReply
	if err := json.Unmarshal(body, &r); err != nil {
		e.t.Fatalf("decode reply: %v", err)
	}
	return r
}

func (e *env) putAdapter(jobID string, data []byte, sha string) (int, []byte) {
	status, _, body := e.do("PUT", "/v1/jobs/"+jobID+"/adapter", data, map[string]string{"Uli-Sha256": sha})
	return status, body
}

type a9FakeNode struct {
	name string
	srv  *httptest.Server
	mu   sync.Mutex
	got  [][]byte
}

func newFakeNode(t *testing.T, name string) *a9FakeNode {
	f := &a9FakeNode{name: name}
	f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		f.mu.Lock()
		f.got = append(f.got, b)
		f.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]string{"role": "assistant", "content": name}}},
		})
	}))
	t.Cleanup(f.srv.Close)
	return f
}

func (f *a9FakeNode) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.got)
}

func (f *a9FakeNode) last() []byte {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.got) == 0 {
		return nil
	}
	return f.got[len(f.got)-1]
}

func chatBody(model string) []byte {
	b, _ := json.Marshal(map[string]any{
		"model":    model,
		"messages": []map[string]string{{"role": "user", "content": "hello there"}},
		"stream":   false,
	})
	return b
}

func (e *env) chat(model string) (int, http.Header, []byte) {
	return e.do("POST", "/v1/chat/completions", chatBody(model), map[string]string{"Content-Type": "application/json"})
}

func answeredBy(t *testing.T, body []byte) string {
	t.Helper()
	var v struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &v); err != nil || len(v.Choices) == 0 {
		t.Fatalf("chat answer %q: %v", body, err)
	}
	return v.Choices[0].Message.Content
}

func (e *env) trainAdapter(name, base string, node *a9FakeNode) {
	e.t.Helper()
	j := e.createJob(name, base, "")
	r := e.heartbeat(beat(node.name+"-trainer", base, node.srv.URL, 0))
	if r.Assign == nil || r.Assign.ID != j.ID {
		e.t.Fatalf("trainer did not receive job %s: %+v", j.ID, r.Assign)
	}
	data := []byte("adapter-bytes-" + name)
	if status, body := e.putAdapter(j.ID, data, a9Sum(data)); status != 200 {
		e.t.Fatalf("put adapter: %d %s", status, body)
	}
}

func TestHR1(t *testing.T) {
	e := newEnv(t)
	status, _, body := e.do("POST", "/v1/jobs?name=banking&base=qwen", a9Dataset(8, ""), nil)
	if status != 201 {
		t.Fatalf("status %d body %s", status, body)
	}
	var j jobs.Job
	if err := json.Unmarshal(body, &j); err != nil {
		t.Fatal(err)
	}
	if j.ID == "" || j.State != jobs.Queued {
		t.Fatalf("job = id %q state %q, want an id and queued", j.ID, j.State)
	}
}

func TestHR2(t *testing.T) {
	e := newEnv(t)
	bad := append(a9Dataset(2, ""), []byte(`{"messages":[{"role":"user","content":"x"}]}`+"\n")...)
	status, _, body := e.do("POST", "/v1/jobs?name=banking&base=qwen", bad, nil)
	if status != 400 || a9ErrCode(body) != "invalid_dataset" {
		t.Fatalf("status %d body %s, want 400 invalid_dataset", status, body)
	}
	status, _, body = e.do("GET", "/v1/jobs", nil, nil)
	var all []jobs.Job
	if status != 200 || json.Unmarshal(body, &all) != nil || len(all) != 0 {
		t.Fatalf("job list status %d body %s, want 200 and no jobs", status, body)
	}
}

func TestHR3(t *testing.T) {
	e := newEnv(t)
	j := e.createJob("banking", "qwen", "")
	r := e.heartbeat(beat("n1", "qwen", "http://n1", 0))
	if r.Assign == nil || r.Assign.ID != j.ID {
		t.Fatalf("assign = %+v, want job %s", r.Assign, j.ID)
	}
	if got := e.getJob(j.ID); got.State != jobs.Training || got.Node != "n1" {
		t.Fatalf("job state %q node %q, want training on n1", got.State, got.Node)
	}
}

func TestHR4(t *testing.T) {
	e := newEnv(t)
	j := e.createJob("banking", "qwen", "")
	r := e.heartbeat(beat("g1", "gemma", "http://g1", 0))
	if r.Assign != nil {
		t.Fatalf("gemma node received %+v", r.Assign)
	}
	if got := e.getJob(j.ID); got.State != jobs.Queued {
		t.Fatalf("job state %q, want queued", got.State)
	}
}

func TestHR5(t *testing.T) {
	e := newEnv(t)
	first := e.createJob("first", "qwen", "")
	e.clk.Advance(time.Minute)
	e.createJob("second", "qwen", "")
	r := e.heartbeat(beat("n1", "qwen", "http://n1", 0))
	if r.Assign == nil || r.Assign.ID != first.ID {
		t.Fatalf("assign = %+v, want the older job %s", r.Assign, first.ID)
	}
}

func TestHR6(t *testing.T) {
	e := newEnv(t)
	first := e.createJob("first", "qwen", "")
	e.clk.Advance(time.Minute)
	second := e.createJob("second", "qwen", "")
	hb := beat("n1", "qwen", "http://n1", 0)
	if r := e.heartbeat(hb); r.Assign == nil || r.Assign.ID != first.ID {
		t.Fatalf("first assign = %+v, want %s", r.Assign, first.ID)
	}
	busy := hb
	busy.Job = &wire.NodeJob{ID: first.ID, Phase: "training", Losses: wire.Losses{From: 1, Values: []float64{}}}
	if r := e.heartbeat(busy); r.Assign != nil {
		t.Fatalf("node reporting its job received %+v", r.Assign)
	}
	r := e.heartbeat(hb)
	if r.Assign == nil || r.Assign.ID != first.ID {
		t.Fatalf("node reporting no job received %+v, want %s again", r.Assign, first.ID)
	}
	if got := e.getJob(second.ID); got.State != jobs.Queued {
		t.Fatalf("second job state %q, want queued", got.State)
	}
}

func TestHR7(t *testing.T) {
	e := newEnv(t)
	j := e.createJob("banking", "qwen", "")
	e.heartbeat(beat("n1", "qwen", "http://n1", 0))
	status, _, ds := e.do("GET", "/v1/jobs/"+j.ID+"/dataset", nil, nil)
	if status != 200 || a9Sum(ds) != j.Dataset.SHA256 || j.Dataset.SHA256 == "" {
		t.Fatalf("dataset status %d hash %s, job sha %s", status, a9Sum(ds), j.Dataset.SHA256)
	}
	data := []byte("adapter-bytes")
	if status, body := e.putAdapter(j.ID, data, a9Sum(data)); status != 200 {
		t.Fatalf("put adapter: %d %s", status, body)
	}
	status, hdr, got := e.do("GET", "/v1/adapters/banking", nil, nil)
	done := e.getJob(j.ID)
	if status != 200 || a9Sum(got) != hdr.Get("Uli-Sha256") || done.Adapter == nil || a9Sum(got) != done.Adapter.SHA256 {
		t.Fatalf("adapter status %d hash %s header %s record %+v", status, a9Sum(got), hdr.Get("Uli-Sha256"), done.Adapter)
	}
}

func TestHR8(t *testing.T) {
	e := newEnv(t)
	j := e.createJob("banking", "qwen", "")
	e.heartbeat(beat("n1", "qwen", "http://n1", 0))
	data := []byte("adapter-bytes")
	status, body := e.putAdapter(j.ID, data, a9Sum([]byte("other")))
	if status != 400 || a9ErrCode(body) != "checksum_mismatch" {
		t.Fatalf("put status %d body %s, want 400 checksum_mismatch", status, body)
	}
	if status, _, _ := e.do("GET", "/v1/adapters/banking", nil, nil); status != 404 {
		t.Fatalf("adapter GET status %d, want 404", status)
	}
	if got := e.getJob(j.ID); got.State != jobs.Training || got.Adapter != nil {
		t.Fatalf("job state %q adapter %+v, want training and none", got.State, got.Adapter)
	}
}

func TestHR9(t *testing.T) {
	e := newEnv(t)
	n := newFakeNode(t, "alpha")
	e.trainAdapter("a", "qwen", n)
	e.heartbeat(beat("alpha", "qwen", n.srv.URL, 0, "a"))
	for _, model := range []string{"qwen:a", "qwen"} {
		status, _, body := e.chat(model)
		if status != 200 || answeredBy(t, body) != "alpha" {
			t.Fatalf("%s: status %d body %s", model, status, body)
		}
		var want, got map[string]any
		_ = json.Unmarshal(chatBody(model), &want)
		if err := json.Unmarshal(n.last(), &got); err != nil || !reflect.DeepEqual(want, got) {
			t.Fatalf("%s: node received %s, want %s", model, n.last(), chatBody(model))
		}
	}
}

func TestHR10(t *testing.T) {
	e := newEnv(t)
	n := newFakeNode(t, "alpha")
	e.createJob("t", "qwen", "")
	e.heartbeat(beat("alpha", "qwen", n.srv.URL, 0))
	cases := []struct {
		model  string
		status int
		code   string
	}{
		{"qwen:A/../b", 400, ""},
		{"qwen:none", 404, "adapter_not_found"},
		{"qwen:t", 409, "adapter_training"},
	}
	for _, c := range cases {
		status, _, body := e.chat(c.model)
		if status != c.status || (c.code != "" && a9ErrCode(body) != c.code) {
			t.Fatalf("%s: status %d body %s, want %d %s", c.model, status, body, c.status, c.code)
		}
	}
	if n.count() != 0 {
		t.Fatalf("node received %d requests, want 0", n.count())
	}
}

func TestHR11(t *testing.T) {
	e := newEnv(t)
	q, g := newFakeNode(t, "qnode"), newFakeNode(t, "gnode")
	e.heartbeat(beat("qnode", "qwen", q.srv.URL, 0))
	e.heartbeat(beat("gnode", "gemma", g.srv.URL, 0))
	for i := 0; i < 3; i++ {
		status, hdr, body := e.chat("qwen")
		if status != 200 || answeredBy(t, body) != "qnode" || hdr.Get("Uli-Node") != "qnode" {
			t.Fatalf("status %d node header %q body %s", status, hdr.Get("Uli-Node"), body)
		}
	}
	if g.count() != 0 {
		t.Fatalf("gemma node received %d requests", g.count())
	}
}

func TestHR12(t *testing.T) {
	e := newEnv(t)
	g, q := newFakeNode(t, "gnode"), newFakeNode(t, "qnode")
	e.heartbeat(beat("gnode", "gemma", g.srv.URL, 0))
	status, _, body := e.chat("qwen")
	if status != 503 || a9ErrCode(body) != "no_node_for_model" {
		t.Fatalf("status %d body %s, want 503 no_node_for_model", status, body)
	}
	e.heartbeat(beat("qnode", "qwen", q.srv.URL, 0))
	if status, _, body := e.chat("qwen"); status != 200 {
		t.Fatalf("live qwen node: status %d body %s", status, body)
	}
	e.clk.Advance(11 * time.Second)
	e.heartbeat(beat("gnode", "gemma", g.srv.URL, 0))
	status, _, body = e.chat("qwen")
	if status != 503 || a9ErrCode(body) != "no_node_for_model" {
		t.Fatalf("silent qwen node: status %d body %s, want 503", status, body)
	}
}

func TestHR13(t *testing.T) {
	e := newEnv(t)
	a, b := newFakeNode(t, "node-a"), newFakeNode(t, "node-b")
	e.trainAdapter("a", "qwen", a)
	e.heartbeat(beat("node-a", "qwen", a.srv.URL, 3, "a"))
	e.heartbeat(beat("node-b", "qwen", b.srv.URL, 0))
	status, hdr, body := e.chat("qwen:a")
	if status != 200 || answeredBy(t, body) != "node-a" || hdr.Get("Uli-Adapter-Cached") != "true" || hdr.Get("Uli-Node") != "node-a" {
		t.Fatalf("status %d node %q cached %q body %s", status, hdr.Get("Uli-Node"), hdr.Get("Uli-Adapter-Cached"), body)
	}
}

func TestHR14(t *testing.T) {
	e := newEnv(t)
	a, b := newFakeNode(t, "node-a"), newFakeNode(t, "node-b")
	e.trainAdapter("a", "qwen", a)
	e.heartbeat(beat("node-a", "qwen", a.srv.URL, 3, "a"))
	e.clk.Advance(11 * time.Second)
	e.heartbeat(beat("node-b", "qwen", b.srv.URL, 0))
	status, hdr, body := e.chat("qwen:a")
	if status != 200 || answeredBy(t, body) != "node-b" || hdr.Get("Uli-Adapter-Cached") != "false" {
		t.Fatalf("status %d node %q cached %q body %s", status, hdr.Get("Uli-Node"), hdr.Get("Uli-Adapter-Cached"), body)
	}
}

func TestHR15(t *testing.T) {
	e := newEnv(t)
	a, b := newFakeNode(t, "node-a"), newFakeNode(t, "node-b")
	e.heartbeat(beat("node-a", "qwen", a.srv.URL, 2))
	e.heartbeat(beat("node-b", "qwen", b.srv.URL, 0))
	status, hdr, body := e.chat("qwen")
	if status != 200 || answeredBy(t, body) != "node-b" || hdr.Get("Uli-Node") != "node-b" {
		t.Fatalf("status %d node %q body %s", status, hdr.Get("Uli-Node"), body)
	}
}

func TestHR16(t *testing.T) {
	e := newEnv(t)
	a, b := newFakeNode(t, "node-a"), newFakeNode(t, "node-b")
	e.heartbeat(beat("node-b", "qwen", b.srv.URL, 1))
	e.heartbeat(beat("node-a", "qwen", a.srv.URL, 1))
	for i := 0; i < 10; i++ {
		status, _, body := e.chat("qwen")
		if status != 200 {
			t.Fatalf("request %d: status %d body %s", i, status, body)
		}
	}
	if a.count() != 10 || b.count() != 0 {
		t.Fatalf("node-a got %d, node-b got %d, want 10 and 0", a.count(), b.count())
	}
}

func flatKeys(v any, out map[string]any) {
	switch x := v.(type) {
	case map[string]any:
		for k, c := range x {
			out[k] = c
			flatKeys(c, out)
		}
	case []any:
		for _, c := range x {
			flatKeys(c, out)
		}
	}
}

func TestHR17(t *testing.T) {
	e := newEnv(t)
	hb := beat("n1", "qwen", "http://127.0.0.1:8081", 0, "banking77")
	e.heartbeat(hb)
	status, _, body := e.do("GET", "/v1/nodes", nil, nil)
	var list []map[string]any
	if status != 200 || json.Unmarshal(body, &list) != nil || len(list) != 1 {
		t.Fatalf("nodes status %d body %s, want one node", status, body)
	}
	keys := map[string]any{}
	flatKeys(list[0], keys)
	if keys["live"] != true {
		t.Fatalf("live = %v, want true", keys["live"])
	}
	var want map[string]any
	raw, _ := json.Marshal(hb)
	_ = json.Unmarshal(raw, &want)
	wantKeys := map[string]any{}
	flatKeys(want, wantKeys)
	for k := range wantKeys {
		if k == "job" {
			continue
		}
		if _, ok := keys[k]; !ok {
			t.Fatalf("node listing lacks field %q: %s", k, body)
		}
	}
	for _, k := range []string{"node", "instance", "url", "base", "queueDepth"} {
		if !reflect.DeepEqual(keys[k], wantKeys[k]) {
			t.Fatalf("field %s = %v, want %v", k, keys[k], wantKeys[k])
		}
	}
}

func TestHR18(t *testing.T) {
	e := newEnv(t)
	noBase := beat("n1", "", "http://n1", 0)
	raw, _ := json.Marshal(noBase)
	if status, _, body := e.do("POST", "/v1/nodes/n1/heartbeat", raw, nil); status != 400 {
		t.Fatalf("heartbeat without base: status %d body %s, want 400", status, body)
	}
	good, _ := json.Marshal(beat("n2", "qwen", "http://n2", 0))
	status, _, body := e.do("POST", "/v1/nodes/n2/heartbeat", good, map[string]string{"Authorization": "Bearer wrong"})
	if status != 401 || a9ErrCode(body) != "unauthorized" {
		t.Fatalf("wrong key: status %d body %s, want 401 unauthorized", status, body)
	}
	status, _, body = e.do("GET", "/v1/nodes", nil, nil)
	var list []map[string]any
	if status != 200 || json.Unmarshal(body, &list) != nil || len(list) != 0 {
		t.Fatalf("nodes status %d body %s, want an empty list", status, body)
	}
}
