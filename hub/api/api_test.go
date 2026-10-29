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
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"uli/hub/api"
	"uli/hub/jobs"
	"uli/hub/store"
	"uli/hub/wire"
)

const (
	key  = "test-key"
	base = "qwen3.5-9b"
)

type clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *clock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *clock) advance(d time.Duration) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
}

type hub struct {
	t   *testing.T
	dir string
	st  *store.Store
	ts  *httptest.Server
	clk *clock
}

func newHub(t *testing.T) *hub {
	t.Helper()
	return openHub(t, t.TempDir(), &clock{t: time.Date(2026, 10, 30, 20, 0, 0, 0, time.UTC)})
}

func openHub(t *testing.T, dir string, clk *clock) *hub {
	t.Helper()
	st, err := store.Open(dir)
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	ts := httptest.NewServer(api.New(st, key, clk.now, &http.Client{}))
	t.Cleanup(ts.Close)
	return &hub{t: t, dir: dir, st: st, ts: ts, clk: clk}
}

type resp struct {
	status int
	header http.Header
	body   []byte
}

func (h *hub) send(method, path string, body io.Reader, hdr map[string]string, auth string) resp {
	h.t.Helper()
	req, err := http.NewRequest(method, h.ts.URL+path, body)
	if err != nil {
		h.t.Fatal(err)
	}
	if auth != "" {
		req.Header.Set("Authorization", auth)
	}
	for k, v := range hdr {
		req.Header.Set(k, v)
	}
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		h.t.Fatalf("%s %s: %v", method, path, err)
	}
	defer res.Body.Close()
	b, err := io.ReadAll(res.Body)
	if err != nil {
		h.t.Fatalf("%s %s: reading body: %v", method, path, err)
	}
	return resp{res.StatusCode, res.Header, b}
}

func (h *hub) do(method, path string, body []byte, hdr map[string]string) resp {
	h.t.Helper()
	return h.send(method, path, bytes.NewReader(body), hdr, "Bearer "+key)
}

func errCode(t *testing.T, r resp) string {
	t.Helper()
	var e struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Code    string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(r.body, &e); err != nil {
		t.Fatalf("status %d body %q is not an error object: %v", r.status, r.body, err)
	}
	return e.Error.Code
}

func wantError(t *testing.T, r resp, status int, code string) {
	t.Helper()
	if r.status != status {
		t.Fatalf("status = %d (%s), want %d %s", r.status, r.body, status, code)
	}
	if got := errCode(t, r); got != code {
		t.Fatalf("error code = %q, want %q", got, code)
	}
}

func wantOK(t *testing.T, r resp) {
	t.Helper()
	if r.status != http.StatusOK {
		t.Fatalf("status = %d (%s), want 200", r.status, r.body)
	}
}

func sum(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

func dataset(rows int) []byte {
	var b strings.Builder
	for i := 0; i < rows; i++ {
		fmt.Fprintf(&b, `{"messages":[{"role":"system","content":"S"},{"role":"user","content":"question %d"},{"role":"assistant","content":"label%d"}]}`+"\n", i, i%3)
	}
	return []byte(b.String())
}

func (h *hub) create(name, baseID, extra string, data []byte) resp {
	h.t.Helper()
	q := "/v1/jobs?name=" + name + "&base=" + baseID + extra
	return h.do("POST", q, data, nil)
}

func (h *hub) mustCreate(name, baseID string, data []byte) jobs.Job {
	h.t.Helper()
	r := h.create(name, baseID, "", data)
	if r.status != http.StatusCreated {
		h.t.Fatalf("create %s: status %d (%s), want 201", name, r.status, r.body)
	}
	var j jobs.Job
	if err := json.Unmarshal(r.body, &j); err != nil {
		h.t.Fatalf("create %s: %v", name, err)
	}
	return j
}

func (h *hub) job(ref string) jobs.Job {
	h.t.Helper()
	r := h.do("GET", "/v1/jobs/"+ref, nil, nil)
	wantOK(h.t, r)
	var j jobs.Job
	if err := json.Unmarshal(r.body, &j); err != nil {
		h.t.Fatal(err)
	}
	return j
}

func heartbeat(node, instance, url string, job *wire.NodeJob) wire.Heartbeat {
	return wire.Heartbeat{
		Node: node, Instance: instance, URL: url, Base: base,
		BaseIdentity: wire.BaseIdentity{Artifact: "Qwen3.5-9B-MLX-4bit-mtp", Revision: "556dcba57d", WeightHash: "w"},
		Adapters:     wire.Adapters{Stored: []string{}, Resident: []string{}, MaxResident: 5},
		Job:          job,
	}
}

func (h *hub) beatWith(hb wire.Heartbeat) wire.HeartbeatReply {
	h.t.Helper()
	body, _ := json.Marshal(hb)
	r := h.do("POST", "/v1/nodes/"+hb.Node+"/heartbeat", body, nil)
	wantOK(h.t, r)
	var reply wire.HeartbeatReply
	if err := json.Unmarshal(r.body, &reply); err != nil {
		h.t.Fatalf("heartbeat reply %q: %v", r.body, err)
	}
	return reply
}

func (h *hub) beat(node, instance string, job *wire.NodeJob) wire.HeartbeatReply {
	h.t.Helper()
	return h.beatWith(heartbeat(node, instance, "http://127.0.0.1:1", job))
}

func report(id, phase string, micro, updates, from int, values ...float64) *wire.NodeJob {
	return &wire.NodeJob{
		ID: id, Phase: phase, MicroSteps: micro, Updates: updates,
		Losses: wire.Losses{From: from, Values: values},
	}
}

func (h *hub) putCheckpoint(id string, data []byte, updates, micro int, sha string) resp {
	h.t.Helper()
	return h.do("PUT", "/v1/jobs/"+id+"/checkpoint", data, map[string]string{
		"Uli-Updates":       strconv.Itoa(updates),
		"Uli-Micro-Steps":   strconv.Itoa(micro),
		"Uli-Sha256":        sha,
		"Uli-Write-Seconds": "0.2",
	})
}

func (h *hub) putAdapter(id string, data []byte, sha string) resp {
	h.t.Helper()
	return h.do("PUT", "/v1/jobs/"+id+"/adapter", data, map[string]string{"Uli-Sha256": sha})
}

func (h *hub) train(name string, rows int) jobs.Job {
	h.t.Helper()
	j := h.mustCreate(name, base, dataset(rows))
	reply := h.beat("n1", "i1", nil)
	if reply.Assign == nil || reply.Assign.ID != j.ID {
		h.t.Fatalf("job %s not assigned: %+v", name, reply.Assign)
	}
	return h.job(j.ID)
}

func (h *hub) succeed(id string, adapter []byte) {
	h.t.Helper()
	wantOK(h.t, h.putAdapter(id, adapter, sum(adapter)))
}

func asMap(t *testing.T, v any) map[string]any {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	return m
}

func TestHP1_EveryRouteNeedsTheKey(t *testing.T) {
	h := newHub(t)
	routes := []struct{ method, path string }{
		{"POST", "/v1/jobs?name=a&base=" + base},
		{"GET", "/v1/jobs"},
		{"GET", "/v1/jobs/j-00000001"},
		{"POST", "/v1/jobs/j-00000001/cancel"},
		{"POST", "/v1/jobs/j-00000001/eval"},
		{"GET", "/v1/nodes"},
		{"POST", "/v1/chat/completions"},
		{"POST", "/v1/nodes/n1/heartbeat"},
		{"GET", "/v1/jobs/j-00000001/dataset"},
		{"GET", "/v1/jobs/j-00000001/checkpoint"},
		{"PUT", "/v1/jobs/j-00000001/checkpoint"},
		{"PUT", "/v1/jobs/j-00000001/adapter"},
		{"GET", "/v1/adapters/banking77"},
	}
	for _, rt := range routes {
		for _, auth := range []string{"", "Bearer wrong-key"} {
			name := fmt.Sprintf("%s %s auth=%q", rt.method, rt.path, auth)
			t.Run(name, func(t *testing.T) {
				h.t = t
				r := h.send(rt.method, rt.path, strings.NewReader("{}"), nil, auth)
				wantError(t, r, http.StatusUnauthorized, "unauthorized")
			})
		}
	}
	h.t = t
	wantOK(t, h.do("GET", "/v1/jobs", nil, nil))
}

func TestHP2_CreateAndGet(t *testing.T) {
	h := newHub(t)
	data := dataset(10)
	r := h.create("banking77", base, "", data)
	if r.status != http.StatusCreated {
		t.Fatalf("status = %d (%s), want 201", r.status, r.body)
	}
	var j jobs.Job
	if err := json.Unmarshal(r.body, &j); err != nil {
		t.Fatal(err)
	}
	if j.State != jobs.Queued || j.Name != "banking77" || j.Base != base {
		t.Errorf("job = state %s name %s base %s", j.State, j.Name, j.Base)
	}
	if !strings.HasPrefix(j.ID, "j-") || len(j.ID) != 10 {
		t.Errorf("id = %q, want j- and 8 hex digits", j.ID)
	}
	if j.Totals.MicroSteps != 30 || j.Totals.Updates != 8 {
		t.Errorf("totals = %+v, want 30 micro-steps and 8 updates", j.Totals)
	}
	if j.Config != jobs.DefaultConfig() {
		t.Errorf("config = %+v, want the defaults", j.Config)
	}
	if j.Dataset.Rows != 10 || j.Dataset.Labels != 3 || j.Dataset.System != "S" || j.Dataset.SHA256 != sum(data) {
		t.Errorf("dataset = %+v", j.Dataset)
	}
	disk, err := os.ReadFile(h.st.DatasetPath(j.ID))
	if err != nil {
		t.Fatalf("dataset not on disk: %v", err)
	}
	if sum(disk) != j.Dataset.SHA256 {
		t.Errorf("dataset on disk hashes to %s, record says %s", sum(disk), j.Dataset.SHA256)
	}
	byID := h.do("GET", "/v1/jobs/"+j.ID, nil, nil)
	byName := h.do("GET", "/v1/jobs/banking77", nil, nil)
	wantOK(t, byID)
	wantOK(t, byName)
	var a, b, c map[string]any
	_ = json.Unmarshal(byID.body, &a)
	_ = json.Unmarshal(byName.body, &b)
	_ = json.Unmarshal(r.body, &c)
	if !reflect.DeepEqual(a, b) || !reflect.DeepEqual(a, c) {
		t.Errorf("records differ:\nid   %s\nname %s\ncreate %s", byID.body, byName.body, r.body)
	}
}

func TestHP3_CreateRefusals(t *testing.T) {
	h := newHub(t)
	h.mustCreate("banking77", base, dataset(4))
	before := names(t, filepath.Join(h.dir, "jobs"))

	t.Run("name taken", func(t *testing.T) {
		h.t = t
		wantError(t, h.create("banking77", base, "", dataset(4)), http.StatusConflict, "name_taken")
	})
	t.Run("65 MiB body", func(t *testing.T) {
		h.t = t
		wantError(t, h.create("big", base, "", make([]byte, 65<<20)), http.StatusRequestEntityTooLarge, "too_large")
	})
	t.Run("epochs 0", func(t *testing.T) {
		h.t = t
		wantError(t, h.create("zero", base, "&epochs=0", dataset(4)), http.StatusBadRequest, "invalid_request")
	})
	t.Run("bad row on line 2", func(t *testing.T) {
		h.t = t
		lines := strings.SplitAfter(string(dataset(3)), "\n")
		bad := lines[0] + "{not json}\n" + lines[2]
		r := h.create("badrows", base, "", []byte(bad))
		wantError(t, r, http.StatusBadRequest, "invalid_dataset")
		var e struct {
			Error struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		_ = json.Unmarshal(r.body, &e)
		if !strings.Contains(e.Error.Message, "2") {
			t.Errorf("message %q does not name line 2", e.Error.Message)
		}
	})
	h.t = t
	if after := names(t, filepath.Join(h.dir, "jobs")); !reflect.DeepEqual(before, after) {
		t.Errorf("job directories %v after refusals, want %v", after, before)
	}
	if got := len(h.st.Jobs()); got != 1 {
		t.Errorf("store holds %d jobs, want 1", got)
	}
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

type chatSeen struct {
	mu     sync.Mutex
	bodies [][]byte
}

func (c *chatSeen) last() []byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.bodies) == 0 {
		return nil
	}
	return c.bodies[len(c.bodies)-1]
}

func fakeNode(t *testing.T) (*httptest.Server, *chatSeen) {
	t.Helper()
	seen := &chatSeen{}
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		seen.mu.Lock()
		seen.bodies = append(seen.bodies, b)
		seen.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","from":"fake-node"}`))
	}))
	t.Cleanup(ts.Close)
	return ts, seen
}

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func sentMessages(t *testing.T, seen *chatSeen) []message {
	t.Helper()
	var req struct {
		Messages []message `json:"messages"`
	}
	b := seen.last()
	if b == nil {
		t.Fatal("the node received no request")
	}
	if err := json.Unmarshal(b, &req); err != nil {
		t.Fatalf("node received %q: %v", b, err)
	}
	return req.Messages
}

func TestHP13_SystemMessageInserted(t *testing.T) {
	h := newHub(t)
	node, seen := fakeNode(t)
	adapter := []byte("adapter bytes")
	rec := store.AdapterRecord{
		ID: "banking77", Base: base, SHA256: sum(adapter), System: "S", Job: "j-00000001",
		Bytes: int64(len(adapter)), Rank: 8, Scale: 10,
	}
	if err := h.st.WriteAdapter(rec, bytes.NewReader(adapter), 1<<20); err != nil {
		t.Fatal(err)
	}
	hb := heartbeat("n1", "i1", node.URL, nil)
	hb.Adapters.Stored = []string{"banking77"}
	h.beatWith(hb)

	chat := func(model string, msgs ...message) resp {
		body, _ := json.Marshal(map[string]any{"model": model, "messages": msgs})
		return h.do("POST", "/v1/chat/completions", body, nil)
	}

	r := chat(base+":banking77", message{"user", "hi"})
	wantOK(t, r)
	if !strings.Contains(string(r.body), "fake-node") {
		t.Errorf("answer %q is not the node's", r.body)
	}
	if r.header.Get("Uli-Node") != "n1" || r.header.Get("Uli-Adapter-Cached") != "true" {
		t.Errorf("headers Uli-Node %q Uli-Adapter-Cached %q", r.header.Get("Uli-Node"), r.header.Get("Uli-Adapter-Cached"))
	}
	if got, want := sentMessages(t, seen), []message{{"system", "S"}, {"user", "hi"}}; !reflect.DeepEqual(got, want) {
		t.Errorf("adapter without system: node got %v, want %v", got, want)
	}

	wantOK(t, chat(base+":banking77", message{"system", "T"}, message{"user", "hi"}))
	if got, want := sentMessages(t, seen), []message{{"system", "T"}, {"user", "hi"}}; !reflect.DeepEqual(got, want) {
		t.Errorf("own system message: node got %v, want %v", got, want)
	}

	wantOK(t, chat(base, message{"user", "hi"}))
	if got, want := sentMessages(t, seen), []message{{"user", "hi"}}; !reflect.DeepEqual(got, want) {
		t.Errorf("base request: node got %v, want %v", got, want)
	}
}

func TestHP14_EvalRecorded(t *testing.T) {
	h := newHub(t)
	j := h.train("banking77", 8)
	h.succeed(j.ID, []byte("adapter"))

	post := func(model string, correct int) {
		body, _ := json.Marshal(map[string]any{"model": model, "correct": correct, "total": 100})
		wantOK(t, h.do("POST", "/v1/jobs/banking77/eval", body, nil))
	}
	post(base+":banking77", 80)
	got := h.job(j.ID)
	if got.Eval.Adapter == nil || got.Eval.Adapter.Correct != 80 || got.Eval.Adapter.Total != 100 || !got.Eval.Adapter.At.Equal(h.clk.now()) {
		t.Errorf("eval.adapter = %+v", got.Eval.Adapter)
	}
	if got.Eval.Base != nil {
		t.Errorf("eval.base = %+v before a base run", got.Eval.Base)
	}
	post(base, 12)
	got = h.job(j.ID)
	if got.Eval.Base == nil || got.Eval.Base.Correct != 12 || got.Eval.Base.Total != 100 {
		t.Errorf("eval.base = %+v", got.Eval.Base)
	}
	if got.Eval.Adapter == nil || got.Eval.Adapter.Correct != 80 {
		t.Errorf("eval.adapter = %+v after the base run", got.Eval.Adapter)
	}
}
