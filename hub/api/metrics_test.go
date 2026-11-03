package api_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"uli/hub/wire"
)

// Tests MX1 to MX5, MX7, MX8 and MX10 of design 0009. MX6 is in hub/cli, MX9 is the existing suite passing unchanged.

type mxEvent map[string]any

func (e mxEvent) str(k string) string { s, _ := e[k].(string); return s }

func (e mxEvent) num(t *testing.T, k string) float64 {
	t.Helper()
	f, ok := e[k].(float64)
	if !ok {
		t.Fatalf("event %v: field %q = %v, want a number", e, k, e[k])
	}
	return f
}

// mxRead returns every event in the hub's metrics directory, in file name then line order.
func mxRead(t *testing.T, dir string) []mxEvent {
	t.Helper()
	files, _ := filepath.Glob(filepath.Join(dir, "metrics", "*.jsonl"))
	var out []mxEvent
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
			if line == "" {
				continue
			}
			var ev mxEvent
			if err := json.Unmarshal([]byte(line), &ev); err != nil {
				t.Fatalf("%s: line %q is not JSON: %v", f, line, err)
			}
			out = append(out, ev)
		}
	}
	return out
}

// mxWait polls until n events named name exist and returns them. Chat events are written as the response ends.
func mxWait(t *testing.T, dir, name string, n int) []mxEvent {
	t.Helper()
	var got []mxEvent
	for deadline := time.Now().Add(3 * time.Second); time.Now().Before(deadline); time.Sleep(20 * time.Millisecond) {
		got = nil
		for _, ev := range mxRead(t, dir) {
			if ev.str("event") == name {
				got = append(got, ev)
			}
		}
		if len(got) >= n {
			return got
		}
	}
	t.Fatalf("want %d %q events in %s/metrics, got %d: %v", n, name, dir, len(got), mxRead(t, dir))
	return nil
}

func (h *tkHub) beat(hb wire.Heartbeat) wire.HeartbeatReply {
	h.t.Helper()
	b, _ := json.Marshal(hb)
	status, body := h.do(apiKey, "POST", "/v1/nodes/"+hb.Node+"/heartbeat", b, nil)
	if status != 200 {
		h.t.Fatalf("heartbeat: %d %s", status, body)
	}
	var r wire.HeartbeatReply
	if err := json.Unmarshal(body, &r); err != nil {
		h.t.Fatal(err)
	}
	return r
}

func (h *tkHub) upload(jobID, name string) {
	h.t.Helper()
	data := []byte("adapter-bytes-" + name)
	status, body := h.do(apiKey, "PUT", "/v1/jobs/"+jobID+"/adapter", data, map[string]string{"Uli-Sha256": a9Sum(data)})
	if status != 200 {
		h.t.Fatalf("put adapter: %d %s", status, body)
	}
}

func (h *tkHub) jobView(ref string) map[string]any {
	h.t.Helper()
	status, body := h.do(apiKey, "GET", "/v1/jobs/"+ref, nil, nil)
	var v map[string]any
	if status != 200 || json.Unmarshal(body, &v) != nil {
		h.t.Fatalf("get job %s: %d %s", ref, status, body)
	}
	return v
}

// usageNode answers chat with a fixed answer and a usage block, as a JSON body or as an SSE stream.
type usageNode struct {
	srv    *httptest.Server
	answer string
	stream []byte // when set, served as the event stream
}

func newUsageNode(t *testing.T, answer string) *usageNode {
	n := &usageNode{answer: answer}
	n.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if n.stream != nil {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, chunk := range bytes.SplitAfter(n.stream, []byte("\n\n")) {
				if len(chunk) == 0 {
					continue
				}
				_, _ = w.Write(chunk)
				w.(http.Flusher).Flush()
				time.Sleep(5 * time.Millisecond)
			}
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]string{"role": "assistant", "content": n.answer}}},
			"usage":   map[string]int{"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
		})
	}))
	t.Cleanup(n.srv.Close)
	return n
}

func mxChatBody(model, prompt string, stream, includeUsage bool) []byte {
	m := map[string]any{
		"model":    model,
		"messages": []map[string]string{{"role": "user", "content": prompt}},
		"stream":   stream,
	}
	if includeUsage {
		m["stream_options"] = map[string]bool{"include_usage": true}
	}
	b, _ := json.Marshal(m)
	return b
}

// trainFor creates a job as key, runs it on the node and uploads its adapter. It returns the job id.
func (h *tkHub) trainFor(key, name, base, nodeURL string) string {
	h.t.Helper()
	j := h.create(key, name)
	r := h.beat(beat("trainer", base, nodeURL, 0))
	if r.Assign == nil || r.Assign.ID != j.ID {
		h.t.Fatalf("trainer assign = %+v, want %s", r.Assign, j.ID)
	}
	h.upload(j.ID, name)
	return j.ID
}

func TestMX1(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	ok := h.create(alice, "bank")
	h.clk.Advance(time.Second) // distinct creation times: routing picks the oldest job
	bad := h.create(alice, "broken")
	h.clk.Advance(30 * time.Second)
	if r := h.beat(beat("n1", "qwen", "http://n1", 0)); r.Assign == nil || r.Assign.ID != ok.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, ok.ID)
	}
	h.upload(ok.ID, "bank")
	h.clk.Advance(time.Minute)
	if r := h.beat(beat("n1", "qwen", "http://n1", 0)); r.Assign == nil || r.Assign.ID != bad.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, bad.ID)
	}
	hb := beat("n1", "qwen", "http://n1", 0)
	hb.Job = &wire.NodeJob{ID: bad.ID, Phase: "ended", Outcome: "failed", Error: "out of memory", MicroSteps: 16, Updates: 4,
		Losses: wire.Losses{From: 1, Values: []float64{}}}
	h.beat(hb)

	created := mxWait(t, h.dir, "job_created", 2)
	c := created[0]
	if c.str("tester") != "alice" || c.str("job") != ok.ID || c.str("base") != "qwen" ||
		c.num(t, "rows") != 8 || c.num(t, "labels") != 3 || c.num(t, "epochs") != 3 || c.num(t, "bytes") != float64(len(a9Dataset(8, ""))) {
		t.Fatalf("job_created = %v, want alice, job %s, base qwen, rows 8, labels 3, epochs 3, bytes %d", c, ok.ID, len(a9Dataset(8, "")))
	}
	if _, err := time.Parse(time.RFC3339, c.str("time")); err != nil {
		t.Fatalf("job_created time %q is not RFC 3339: %v", c.str("time"), err)
	}
	started := mxWait(t, h.dir, "job_started", 2)
	if started[0].str("job") != ok.ID || started[0].str("node") != "n1" || started[0].str("tester") != "alice" {
		t.Fatalf("job_started = %v, want job %s on n1 for alice", started[0], ok.ID)
	}
	ended := mxWait(t, h.dir, "job_ended", 2)
	if ended[0].str("job") != ok.ID || ended[0].str("outcome") != "succeeded" || ended[0].str("tester") != "alice" || ended[0].str("error_code") != "" {
		t.Fatalf("first job_ended = %v, want succeeded with no error code", ended[0])
	}
	f := ended[1]
	if f.str("job") != bad.ID || f.str("outcome") != "failed" || f.str("tester") != "alice" || f.str("error_code") == "" ||
		f.num(t, "updates") != 4 {
		t.Fatalf("second job_ended = %v, want failed with an error code and 4 updates", f)
	}
	if n := len(mxWait(t, h.dir, "job_started", 2)); n != 2 {
		t.Fatalf("job_started events = %d, want 2", n)
	}
}

func TestMX2(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	node := newUsageNode(t, "the answer")
	jobID := h.trainFor(alice, "bank", "qwen", node.srv.URL)
	h.beat(beat("n1", "qwen", node.srv.URL, 0))

	hdr := map[string]string{"Content-Type": "application/json"}
	if status, body := h.do(alice, "POST", "/v1/chat/completions", mxChatBody("qwen", "hello", false, false), hdr); status != 200 {
		t.Fatalf("base chat: %d %s", status, body)
	}
	if status, body := h.do(alice, "POST", "/v1/chat/completions", mxChatBody("qwen:bank", "hello", false, false), hdr); status != 200 {
		t.Fatalf("adapter chat: %d %s", status, body)
	}
	chats := mxWait(t, h.dir, "chat", 2)
	for i, want := range []struct{ kind, job string }{{"base", ""}, {"adapter", jobID}} {
		c := chats[i]
		if c.str("model_kind") != want.kind || c.str("job") != want.job || c.str("tester") != "alice" || c.str("node") != "n1" ||
			c.num(t, "status") != 200 || c.num(t, "prompt_tokens") != 11 || c.num(t, "completion_tokens") != 7 || c["stream"] != false {
			t.Fatalf("chat %d = %v, want %s job %q, alice, n1, 200, tokens 11 and 7, stream false", i, c, want.kind, want.job)
		}
		if c.num(t, "total_ms") < 0 || c.num(t, "ttfb_ms") < 0 {
			t.Fatalf("chat %d timings = %v", i, c)
		}
	}
	if status, _ := h.do(alice, "POST", "/v1/chat/completions", mxChatBody("qwen:nope", "hello", false, false), hdr); status != 404 {
		t.Fatalf("unknown adapter status %d, want 404", status)
	}
}

func TestMX3(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	node := newUsageNode(t, "x")
	h.beat(beat("n1", "qwen", node.srv.URL, 0))
	hdr := map[string]string{"Content-Type": "application/json"}

	withUsage := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"he\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"llo\"}}]}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":21,\"completion_tokens\":5,\"total_tokens\":26}}\n\n" +
		"data: [DONE]\n\n")
	noUsage := []byte("data: {\"choices\":[{\"delta\":{\"content\":\"he\"}}]}\n\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"llo\"}}]}\n\n" +
		"data: [DONE]\n\n")

	node.stream = withUsage
	status, got := h.do(alice, "POST", "/v1/chat/completions", mxChatBody("qwen", "hi", true, true), hdr)
	if status != 200 || !bytes.Equal(got, withUsage) {
		t.Fatalf("stream with usage: status %d body %q, want the node's bytes %q", status, got, withUsage)
	}
	node.stream = noUsage
	status, got = h.do(alice, "POST", "/v1/chat/completions", mxChatBody("qwen", "hi", true, false), hdr)
	if status != 200 || !bytes.Equal(got, noUsage) {
		t.Fatalf("stream without usage: status %d body %q, want the node's bytes %q", status, got, noUsage)
	}

	chats := mxWait(t, h.dir, "chat", 2)
	a, b := chats[0], chats[1]
	if a["stream"] != true || a.num(t, "prompt_tokens") != 21 || a.num(t, "completion_tokens") != 5 {
		t.Fatalf("stream with usage event = %v, want stream true and tokens 21 and 5", a)
	}
	pt, pok := b["prompt_tokens"]
	ct, cok := b["completion_tokens"]
	if b["stream"] != true || !pok || !cok || pt != nil || ct != nil {
		t.Fatalf("stream without usage event = %v, want stream true and both token counts present and null", b)
	}
	if a.num(t, "ttfb_ms") > a.num(t, "total_ms") {
		t.Fatalf("ttfb_ms %v exceeds total_ms %v", a["ttfb_ms"], a["total_ms"])
	}
}

func TestMX4(t *testing.T) {
	h := newTKHub(t)
	aliceKey := h.tester("alice")
	node := newUsageNode(t, "MARKER_ANSWER_5d1")
	var ds strings.Builder
	for i := 0; i < 8; i++ {
		b, _ := json.Marshal(map[string]any{"messages": []map[string]string{
			{"role": "system", "content": "MARKER_SYSTEM_3c8"},
			{"role": "user", "content": fmt.Sprintf("MARKER_ROW_9f2 %d", i)},
			{"role": "assistant", "content": fmt.Sprintf("MARKER_LABEL_%d", i%3)},
		}})
		ds.Write(b)
		ds.WriteByte('\n')
	}
	status, body := h.do(aliceKey, "POST", "/v1/jobs?name=bank&base=qwen", []byte(ds.String()), nil)
	if status != 201 {
		t.Fatalf("create: %d %s", status, body)
	}
	var j struct{ ID string }
	_ = json.Unmarshal(body, &j)
	if r := h.beat(beat("n1", "qwen", node.srv.URL, 0)); r.Assign == nil {
		t.Fatal("no assignment")
	}
	h.upload(j.ID, "bank")
	h.do(aliceKey, "POST", "/v1/jobs/bank/eval", []byte(`{"model":"qwen:bank","correct":3,"total":8}`), nil)
	hdr := map[string]string{"Content-Type": "application/json"}
	for _, model := range []string{"qwen", "qwen:bank"} {
		if status, body := h.do(aliceKey, "POST", "/v1/chat/completions", mxChatBody(model, "MARKER_PROMPT_7a4", false, false), hdr); status != 200 {
			t.Fatalf("chat %s: %d %s", model, status, body)
		}
	}
	mxWait(t, h.dir, "chat", 2)
	mxWait(t, h.dir, "job_ended", 1)

	files, _ := filepath.Glob(filepath.Join(h.dir, "metrics", "*.jsonl"))
	if len(files) == 0 {
		t.Fatal("no metrics files were written")
	}
	for _, f := range files {
		b, _ := os.ReadFile(f)
		for _, bad := range []string{"MARKER_", "hello", aliceKey, apiKey} {
			if bytes.Contains(b, []byte(bad)) {
				t.Fatalf("%s contains %q:\n%s", f, bad, b)
			}
		}
	}
}

func TestMX5(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	h.create(alice, "bank")
	for _, c := range []struct {
		model   string
		correct int
	}{{"qwen:bank", 7}, {"qwen", 3}} {
		body, _ := json.Marshal(map[string]any{"model": c.model, "correct": c.correct, "total": 8})
		if status, b := h.do(alice, "POST", "/v1/jobs/bank/eval", body, nil); status != 200 {
			t.Fatalf("eval: %d %s", status, b)
		}
	}
	evs := mxWait(t, h.dir, "eval_recorded", 2)
	for i, want := range []struct {
		side    string
		correct float64
	}{{"adapter", 7}, {"base", 3}} {
		e := evs[i]
		if e.str("side") != want.side || e.num(t, "correct") != want.correct || e.num(t, "total") != 8 || e.str("tester") != "alice" || e.str("job") == "" {
			t.Fatalf("eval_recorded %d = %v, want side %s, correct %v, total 8, alice and a job", i, e, want.side, want.correct)
		}
	}
	if status, _ := h.do(alice, "POST", "/v1/jobs/bank/eval", []byte(`{"model":"qwen","correct":9,"total":8}`), nil); status != 400 {
		t.Fatalf("invalid eval status %d, want 400", status)
	}
	if n := len(mxWait(t, h.dir, "eval_recorded", 2)); n != 2 {
		t.Fatalf("a rejected eval wrote an event: %d events", n)
	}
}

func TestMX7(t *testing.T) {
	h := newTKHub(t)
	h.create(apiKey, "first")
	mxWait(t, h.dir, "job_created", 1)
	day1 := filepath.Join(h.dir, "metrics", "2026-11-02.jsonl")
	before, err := os.ReadFile(day1)
	if err != nil || len(before) == 0 {
		t.Fatalf("read %s: %v", day1, err)
	}
	h.create(apiKey, "second")
	h.clk.Advance(13 * time.Hour) // 2026-11-03 01:00 UTC
	h.create(apiKey, "third")
	mxWait(t, h.dir, "job_created", 3)

	after, _ := os.ReadFile(day1)
	if !bytes.HasPrefix(after, before) || bytes.Count(after, []byte("\n")) != 2 {
		t.Fatalf("%s after later events = %q, want the earlier lines %q unchanged plus one more line", day1, after, before)
	}
	day2 := filepath.Join(h.dir, "metrics", "2026-11-03.jsonl")
	b2, err := os.ReadFile(day2)
	if err != nil || bytes.Count(b2, []byte("\n")) != 1 || !bytes.Contains(b2, []byte("2026-11-03T01:00:00Z")) {
		t.Fatalf("%s = %q, %v, want exactly the one event of the new UTC day", day2, b2, err)
	}
	files, _ := filepath.Glob(filepath.Join(h.dir, "metrics", "*"))
	if len(files) != 2 {
		t.Fatalf("metrics files = %v, want exactly two", files)
	}
	for _, f := range files {
		st, _ := os.Stat(f)
		if st.Mode().Perm() != 0o600 {
			t.Fatalf("%s mode %v, want 0600", f, st.Mode().Perm())
		}
	}
	for _, ev := range mxRead(t, h.dir) {
		if ev.str("tester") != "" {
			t.Fatalf("operator event has tester %q, want empty: %v", ev.str("tester"), ev)
		}
	}
}

func TestMX8(t *testing.T) {
	h := newTKHub(t)
	mdir := filepath.Join(h.dir, "metrics")
	if err := os.MkdirAll(mdir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(mdir, 0o500); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(mdir, 0o700) })

	node := newUsageNode(t, "the answer")
	j := h.create(apiKey, "bank")
	if r := h.beat(beat("n1", "qwen", node.srv.URL, 0)); r.Assign == nil || r.Assign.ID != j.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, j.ID)
	}
	h.upload(j.ID, "bank")
	hdr := map[string]string{"Content-Type": "application/json"}
	for _, model := range []string{"qwen", "qwen:bank"} {
		status, body := h.do(apiKey, "POST", "/v1/chat/completions", mxChatBody(model, "hello", false, false), hdr)
		if status != 200 || answeredBy(t, body) != "the answer" {
			t.Fatalf("chat %s: %d %s, want 200 and the node's answer", model, status, body)
		}
	}
	if status, b := h.do(apiKey, "POST", "/v1/jobs/bank/eval", []byte(`{"model":"qwen","correct":1,"total":2}`), nil); status != 200 {
		t.Fatalf("eval: %d %s", status, b)
	}
	if got := h.jobView("bank"); got["state"] != "succeeded" {
		t.Fatalf("job state %v, want succeeded", got["state"])
	}
	// Once the directory is writable again, recording resumes without a restart.
	if err := os.Chmod(mdir, 0o700); err != nil {
		t.Fatal(err)
	}
	h.create(apiKey, "after")
	mxWait(t, h.dir, "job_created", 1)
}

func TestMX10(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	with := h.create(alice, "withtokens")
	hb := beat("n1", "qwen", "http://n1", 0)
	if r := h.beat(hb); r.Assign == nil || r.Assign.ID != with.ID {
		t.Fatalf("assign = %+v", r.Assign)
	}
	hb.Job = &wire.NodeJob{ID: with.ID, Phase: "training", MicroSteps: 8, Updates: 2, Tokens: 1234, Losses: wire.Losses{From: 1, Values: []float64{1, 2}}}
	h.beat(hb)
	progress := func(ref string) map[string]any {
		p, _ := h.jobView(ref)["progress"].(map[string]any)
		return p
	}
	if p := progress("withtokens"); p["tokens"] != float64(1234) || p["microSteps"] != float64(8) {
		t.Fatalf("progress = %v, want tokens 1234 beside microSteps 8", p)
	}
	h.upload(with.ID, "withtokens")
	if p := progress("withtokens"); p["tokens"] != float64(1234) {
		t.Fatalf("progress after success = %v, want tokens 1234 kept", p)
	}

	// A report without the field is accepted as 0 tokens.
	without := h.create(alice, "notokens")
	if r := h.beat(beat("n1", "qwen", "http://n1", 0)); r.Assign == nil || r.Assign.ID != without.ID {
		t.Fatalf("assign = %+v", r.Assign)
	}
	raw, _ := json.Marshal(map[string]any{
		"node": "n1", "instance": "n1-instance", "url": "http://n1", "base": "qwen",
		"adapters": map[string]any{"stored": []string{}, "resident": []string{}, "maxResident": 5},
		"job": map[string]any{"id": without.ID, "phase": "ended", "microSteps": 4, "updates": 1, "outcome": "failed", "error": "boom",
			"losses": map[string]any{"from": 1, "values": []float64{}}},
	})
	if status, body := h.do(apiKey, "POST", "/v1/nodes/n1/heartbeat", raw, nil); status != 200 {
		t.Fatalf("report without tokens: %d %s", status, body)
	}
	if p := progress("notokens"); p["tokens"] != float64(0) {
		t.Fatalf("progress without tokens = %v, want tokens 0", p)
	}

	ended := mxWait(t, h.dir, "job_ended", 2)
	if ended[0].str("job") != with.ID || ended[0].num(t, "tokens") != 1234 {
		t.Fatalf("job_ended with tokens = %v, want 1234", ended[0])
	}
	if ended[1].str("job") != without.ID || ended[1].num(t, "tokens") != 0 {
		t.Fatalf("job_ended without tokens = %v, want 0", ended[1])
	}
}

// MX10: the adapter upload states the node's final token total; the job ends with it.
func TestMX10UploadTokens(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	j := h.create(alice, "exact")
	hb := beat("n1", "qwen", "http://n1", 0)
	if r := h.beat(hb); r.Assign == nil || r.Assign.ID != j.ID {
		t.Fatalf("assign = %+v", r.Assign)
	}
	hb.Job = &wire.NodeJob{ID: j.ID, Phase: "training", MicroSteps: 8, Updates: 2, Tokens: 100, Losses: wire.Losses{From: 1, Values: []float64{1}}}
	h.beat(hb)
	data := []byte("adapter-bytes-exact")
	status, body := h.do(apiKey, "PUT", "/v1/jobs/"+j.ID+"/adapter", data, map[string]string{"Uli-Sha256": a9Sum(data), "Uli-Tokens": "140"})
	if status != 200 {
		t.Fatalf("put adapter: %d %s", status, body)
	}
	if p, _ := h.jobView("exact")["progress"].(map[string]any); p["tokens"] != float64(140) {
		t.Fatalf("progress = %v, want tokens 140 from the upload", p)
	}
	if ended := mxWait(t, h.dir, "job_ended", 1); ended[0].num(t, "tokens") != 140 {
		t.Fatalf("job_ended = %v, want tokens 140", ended[0])
	}
}

// MX13: events that name a node also carry its kind from the heartbeat; no kind in the heartbeat means uli-node.
func TestMX13(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	node := newUsageNode(t, "the answer")
	hdr := map[string]string{"Content-Type": "application/json"}

	j1 := h.create(alice, "hosted")
	hb := beat("hosted-node", "qwen", node.srv.URL, 0)
	hb.Kind = "darkbloom-provider"
	if r := h.beat(hb); r.Assign == nil || r.Assign.ID != j1.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, j1.ID)
	}
	h.clk.Advance(time.Second)
	h.upload(j1.ID, "hosted")
	if status, body := h.do(alice, "POST", "/v1/chat/completions", mxChatBody("qwen", "hello", false, false), hdr); status != 200 {
		t.Fatalf("chat on the hosted node: %d %s", status, body)
	}

	// A heartbeat that omits kind, as an older node sends it, is a uli-node.
	h.clk.Advance(time.Second)
	j2 := h.create(alice, "plain")
	raw, _ := json.Marshal(beat("plain-node", "qwen", node.srv.URL, 0))
	if bytes.Contains(raw, []byte(`"kind":"uli-node"`)) {
		t.Fatalf("test beat already names a kind: %s", raw)
	}
	if status, body := h.do(apiKey, "POST", "/v1/nodes/plain-node/heartbeat", raw, nil); status != 200 {
		t.Fatalf("heartbeat: %d %s", status, body)
	}
	h.upload(j2.ID, "plain")

	started := mxWait(t, h.dir, "job_started", 2)
	ended := mxWait(t, h.dir, "job_ended", 2)
	for i, want := range []struct{ job, node, kind string }{{j1.ID, "hosted-node", "darkbloom-provider"}, {j2.ID, "plain-node", "uli-node"}} {
		if started[i].str("job") != want.job || started[i].str("node") != want.node || started[i].str("node_kind") != want.kind {
			t.Fatalf("job_started %d = %v, want job %s on %s with node_kind %s", i, started[i], want.job, want.node, want.kind)
		}
		if ended[i].str("job") != want.job || ended[i].str("node_kind") != want.kind {
			t.Fatalf("job_ended %d = %v, want job %s with node_kind %s", i, ended[i], want.job, want.kind)
		}
	}
	chats := mxWait(t, h.dir, "chat", 1)
	if c := chats[0]; c.str("node") != "hosted-node" && c.str("node") != "plain-node" {
		t.Fatalf("chat = %v, want a node", c)
	} else if want := map[string]string{"hosted-node": "darkbloom-provider", "plain-node": "uli-node"}[c.str("node")]; c.str("node_kind") != want {
		t.Fatalf("chat on %s has node_kind %q, want %q", c.str("node"), c.str("node_kind"), want)
	}
}

// Tests MX15 to MX19 of design 0009, section 7 (audit R12).

func mxChats(t *testing.T, dir string) []mxEvent {
	t.Helper()
	var out []mxEvent
	for _, ev := range mxRead(t, dir) {
		if ev.str("event") == "chat" {
			out = append(out, ev)
		}
	}
	return out
}

// createSystem creates a job whose rows carry a system message, so its adapter has one.
func (h *tkHub) createSystem(key, name, system string) jobsID {
	h.t.Helper()
	status, body := h.do(key, "POST", "/v1/jobs?name="+name+"&base=qwen", a9Dataset(8, system), nil)
	var j jobsID
	if status != 201 || json.Unmarshal(body, &j) != nil {
		h.t.Fatalf("create %s: %d %s", name, status, body)
	}
	return j
}

type jobsID struct {
	ID string `json:"id"`
}

// MX15: a chat refused before routing still writes one chat event with its status and names no node.
func TestMX15(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	node := newUsageNode(t, "the answer")
	sys := h.createSystem(alice, "sysjob", "SYS")
	if r := h.beat(beat("n1", "qwen", node.srv.URL, 0)); r.Assign == nil || r.Assign.ID != sys.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, sys.ID)
	}
	h.upload(sys.ID, "sysjob")
	h.clk.Advance(time.Second)
	h.create(alice, "queued") // the node is free but the job is queued until a heartbeat: the adapter is not ready
	hdr := map[string]string{"Content-Type": "application/json"}
	big := append([]byte(`{"model":"qwen","pad":"`), bytes.Repeat([]byte("x"), 1<<20)...)
	big = append(big, []byte(`"}`)...)

	cases := []struct {
		name   string
		body   []byte
		status int
		code   string
	}{
		{"not json", []byte("this is not json"), 400, "invalid_request"},
		{"bad name", mxChatBody("qwen:Bad Name", "hi", false, false), 400, "invalid_name"},
		{"bad messages", []byte(`{"model":"qwen:sysjob","messages":"oops"}`), 400, "invalid_request"},
		{"unknown adapter", mxChatBody("qwen:nope", "hi", false, false), 404, "adapter_not_found"},
		{"adapter still training", mxChatBody("qwen:queued", "hi", false, false), 409, "adapter_training"},
		{"too large", big, 413, "too_large"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			before := len(mxChats(t, h.dir))
			status, body := h.do(alice, "POST", "/v1/chat/completions", c.body, hdr)
			tkCode(t, status, body, c.status, c.code)
			var got []mxEvent
			for deadline := time.Now().Add(time.Second); time.Now().Before(deadline); time.Sleep(20 * time.Millisecond) {
				if got = mxChats(t, h.dir); len(got) > before {
					break
				}
			}
			if len(got) != before+1 {
				t.Fatalf("chat events %d, want %d: the refused request wrote %d", len(got), before+1, len(got)-before)
			}
			ev := got[len(got)-1]
			if ev.num(t, "status") != float64(c.status) || ev.str("tester") != "alice" {
				t.Fatalf("event = %v, want status %d for alice", ev, c.status)
			}
			if _, has := ev["node_kind"]; has || ev.str("node") != "" {
				t.Fatalf("event = %v, a refused request names no node and no node_kind", ev)
			}
		})
	}
}

// MX18: the job record keeps the node kind from the first assignment, so a restart before any heartbeat loses nothing.
func TestMX18(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	cancelled := h.create(alice, "to-cancel")
	h.clk.Advance(time.Second)
	uploaded := h.create(alice, "to-upload")
	for i, id := range []string{cancelled.ID, uploaded.ID} {
		hb := beat(fmt.Sprintf("d%d", i+1), "qwen", "http://127.0.0.1:1", 0)
		hb.Kind = "darkbloom-provider"
		if r := h.beat(hb); r.Assign == nil || r.Assign.ID != id {
			t.Fatalf("assign %d = %+v, want %s", i, r.Assign, id)
		}
	}
	h.open() // a restart: no node has sent a heartbeat since
	if status, body := h.do(alice, "POST", "/v1/jobs/to-cancel/cancel", nil, nil); status != 200 {
		t.Fatalf("cancel: %d %s", status, body)
	}
	h.upload(uploaded.ID, "to-upload")
	ended := mxWait(t, h.dir, "job_ended", 2)
	for _, e := range ended {
		if e.str("node_kind") != "darkbloom-provider" {
			t.Errorf("job_ended %v, want node_kind darkbloom-provider from the job's start", e)
		}
	}
	if ended[0].str("outcome") != "cancelled" || ended[1].str("outcome") != "succeeded" {
		t.Fatalf("job_ended outcomes = %v, %v, want cancelled then succeeded", ended[0], ended[1])
	}
}

// MX19: examples and epochs in job_ended.
func TestMX19ExamplesEpochs(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	bad := h.create(alice, "broken") // 8 rows
	hb := beat("n1", "qwen", "http://n1", 0)
	if r := h.beat(hb); r.Assign == nil || r.Assign.ID != bad.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, bad.ID)
	}
	hb.Job = &wire.NodeJob{ID: bad.ID, Phase: "ended", Outcome: "failed", Error: "boom", MicroSteps: 16, Updates: 4,
		Losses: wire.Losses{From: 1, Values: []float64{}}}
	h.beat(hb)
	e := mxWait(t, h.dir, "job_ended", 1)[0]
	if e.num(t, "examples") != 16 || e.num(t, "epochs") != 2 {
		t.Fatalf("failed job_ended = %v, want examples 16 and epochs 2 (16 micro-steps over 8 rows)", e)
	}

	h.clk.Advance(time.Second)
	ok := h.create(alice, "fine")
	if r := h.beat(beat("n1", "qwen", "http://n1", 0)); r.Assign == nil || r.Assign.ID != ok.ID {
		t.Fatalf("assign = %+v, want %s", r.Assign, ok.ID)
	}
	h.upload(ok.ID, "fine") // an upload counts the whole run: 8 rows over 3 epochs
	e = mxWait(t, h.dir, "job_ended", 2)[1]
	if e.num(t, "examples") != 24 || e.num(t, "epochs") != 3 {
		t.Fatalf("succeeded job_ended = %v, want examples 24 and epochs 3", e)
	}
}

// MX19: a cancel through the API writes job_ended with outcome cancelled.
func TestMX19Cancel(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	h.create(alice, "doomed")
	if status, body := h.do(alice, "POST", "/v1/jobs/doomed/cancel", nil, nil); status != 200 {
		t.Fatalf("cancel: %d %s", status, body)
	}
	e := mxWait(t, h.dir, "job_ended", 1)[0]
	if e.str("outcome") != "cancelled" || e.str("tester") != "alice" || e.str("job") == "" {
		t.Fatalf("job_ended = %v, want cancelled for alice", e)
	}
}

// MX19: a chat with no node to serve it, answered 503, still writes its event.
func TestMX19NoNodeChat(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	status, body := h.do(alice, "POST", "/v1/chat/completions", mxChatBody("qwen", "hi", false, false), map[string]string{"Content-Type": "application/json"})
	tkCode(t, status, body, 503, "no_node_for_model")
	c := mxWait(t, h.dir, "chat", 1)[0]
	if c.num(t, "status") != 503 || c.str("tester") != "alice" || c.str("model_kind") != "base" {
		t.Fatalf("chat event = %v, want status 503 for alice on the base", c)
	}
}

// MX19: an event just before 00:00 UTC lands in that UTC day's file whatever the clock's zone.
func TestMX19UTC(t *testing.T) {
	h := newTKHub(t)
	zone := time.FixedZone("UTC+2", 2*3600)
	h.clk.t = time.Date(2026, 11, 2, 23, 30, 0, 0, time.UTC).In(zone) // 01:30 on 11-03 locally
	h.create(apiKey, "late")
	mxWait(t, h.dir, "job_created", 1)
	b, err := os.ReadFile(filepath.Join(h.dir, "metrics", "2026-11-02.jsonl"))
	if err != nil || !bytes.Contains(b, []byte("2026-11-02T23:30:00Z")) {
		t.Fatalf("2026-11-02.jsonl = %q, %v, want the event at 2026-11-02T23:30:00Z", b, err)
	}
	if files, _ := filepath.Glob(filepath.Join(h.dir, "metrics", "*")); len(files) != 1 {
		t.Fatalf("metrics files = %v, want only 2026-11-02.jsonl", files)
	}
}

// MX19: a stream whose final usage line has no trailing newline still records its tokens, and the client gets the node's bytes.
func TestMX19StreamNoTrailingNewline(t *testing.T) {
	h := newTKHub(t)
	alice := h.tester("alice")
	node := newUsageNode(t, "x")
	h.beat(beat("n1", "qwen", node.srv.URL, 0))
	node.stream = []byte("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":21,\"completion_tokens\":5,\"total_tokens\":26}}")
	status, got := h.do(alice, "POST", "/v1/chat/completions", mxChatBody("qwen", "hi", true, true), map[string]string{"Content-Type": "application/json"})
	if status != 200 || !bytes.Equal(got, node.stream) {
		t.Fatalf("stream: status %d body %q, want the node's bytes %q", status, got, node.stream)
	}
	c := mxWait(t, h.dir, "chat", 1)[0]
	if c.num(t, "prompt_tokens") != 21 || c.num(t, "completion_tokens") != 5 {
		t.Fatalf("chat event = %v, want tokens 21 and 5 from the unterminated last line", c)
	}
}
