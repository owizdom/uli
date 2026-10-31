package cli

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
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"uli/hub/jobs"
	"uli/hub/routing"
)

type result struct {
	out, errOut string
	code        int
}

func runCLI(t *testing.T, env map[string]string, stdin string, args ...string) result {
	t.Helper()
	var out, errOut bytes.Buffer
	var code int
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Fatalf("Run panicked: %v", r)
			}
		}()
		code = Run(Env{
			Args:   args,
			Stdin:  strings.NewReader(stdin),
			Stdout: &out,
			Stderr: &errOut,
			Getenv: func(k string) string { return env[k] },
			Now:    func() time.Time { return fixedNow },
			HTTP:   http.DefaultClient,
			TTY:    false,
		})
	}()
	return result{out.String(), errOut.String(), code}
}

type recorded struct {
	Method, Path, Query, Auth string
	Body                      []byte
}

type fakeHub struct {
	*httptest.Server
	mu   sync.Mutex
	reqs []recorded
}

func newFakeHub(t *testing.T, h func(w http.ResponseWriter, r *http.Request, body []byte)) *fakeHub {
	t.Helper()
	f := &fakeHub{}
	f.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		f.mu.Lock()
		f.reqs = append(f.reqs, recorded{r.Method, r.URL.Path, r.URL.RawQuery, r.Header.Get("Authorization"), body})
		f.mu.Unlock()
		h(w, r, body)
	}))
	t.Cleanup(f.Close)
	return f
}

func (f *fakeHub) requests() []recorded {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]recorded(nil), f.reqs...)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

type nodeJSON struct {
	routing.Node
	Live bool `json:"live"`
}

func hubEnv(f *fakeHub) map[string]string {
	return map[string]string{"ULI_API_KEY": "k-test", "ULI_HUB": f.URL, "HOME": "/nonexistent"}
}

func chatRow(system, user, assistant string) string {
	var msgs []map[string]string
	if system != "" {
		msgs = append(msgs, map[string]string{"role": "system", "content": system})
	}
	msgs = append(msgs, map[string]string{"role": "user", "content": user}, map[string]string{"role": "assistant", "content": assistant})
	b, _ := json.Marshal(map[string]any{"messages": msgs})
	return string(b) + "\n"
}

func writeFile(t *testing.T, dir, name, content string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func submitHub(t *testing.T) *fakeHub {
	t.Helper()
	queued := baseJob("j-7f3a0c11", "banking77", jobs.Queued)
	assigned := queued
	assigned.State = jobs.Training
	assigned.Node = "macbook-pro"
	return newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) {
		switch {
		case r.Method == "POST" && r.URL.Path == "/v1/jobs":
			writeJSON(w, 201, queued)
		case r.Method == "GET" && r.URL.Path == "/v1/jobs/j-7f3a0c11":
			writeJSON(w, 200, assigned)
		case r.Method == "GET" && r.URL.Path == "/v1/nodes":
			writeJSON(w, 200, []nodeJSON{{macNode(), true}})
		default:
			http.NotFound(w, r)
		}
	})
}

func TestHC4(t *testing.T) {
	dir := t.TempDir()
	var sb strings.Builder
	for i := 0; i < 19; i++ {
		sb.WriteString(chatRow("sys", fmt.Sprintf("query %02d", i), []string{"card_arrival", "lost_card"}[i%2]))
	}
	pad := 4096 - sb.Len() - len(chatRow("sys", "", "card_arrival"))
	sb.WriteString(chatRow("sys", strings.Repeat("x", pad), "card_arrival"))
	data := sb.String()
	if len(data) != 4096 {
		t.Fatalf("fixture is %d bytes", len(data))
	}
	file := writeFile(t, dir, "banking77.jsonl", data)
	sum := sha256.Sum256([]byte(data))
	hexSum := hex.EncodeToString(sum[:])

	f := submitHub(t)
	r := runCLI(t, hubEnv(f), "", "submit", file, "--base", "qwen3.5-9b", "--name", "banking77", "--hub", f.URL)
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	want := "dataset 20 examples · 2 labels · 0 bad rows · 4 KB\n" +
		"uploaded sha256 " + hexSum[:4] + "…" + hexSum[len(hexSum)-4:] + "\n" +
		"assigned node macbook-pro · qwen3.5-9b resident · idle\n" +
		"job banking77 (j-7f3a0c11) queued → training\n"
	if r.out != want {
		t.Fatalf("stdout\n got:\n%s\nwant:\n%s", r.out, want)
	}
	post := f.requests()[0]
	if post.Method != "POST" || post.Path != "/v1/jobs" || post.Auth != "Bearer k-test" {
		t.Fatalf("first request %+v", post)
	}
	if !strings.Contains(post.Query, "name=banking77") || !strings.Contains(post.Query, "base=qwen3.5-9b") {
		t.Fatalf("query %q", post.Query)
	}
	if string(post.Body) != data {
		t.Fatalf("uploaded body differs from the file")
	}

	bad := chatRow("sys", "ok", "a") +
		`{"messages":[{"role":"user","content":"no answer"}]}` + "\n" +
		chatRow("sys", "ok", "a") + chatRow("sys", "ok", "a") +
		`{"messages":[{"role":"user","content":""},{"role":"assistant","content":"a"}]}` + "\n"
	badFile := writeFile(t, dir, "bad.jsonl", bad)
	g := submitHub(t)
	r = runCLI(t, hubEnv(g), "", "submit", badFile, "--base", "qwen3.5-9b", "--name", "bad", "--hub", g.URL)
	if r.code != 1 {
		t.Fatalf("bad file: exit %d, want 1", r.code)
	}
	all := r.out + r.errOut
	if !strings.Contains(all, "line 2") || !strings.Contains(all, "line 5") {
		t.Fatalf("bad file output names no lines 2 and 5: %q", all)
	}
	if n := len(g.requests()); n != 0 {
		t.Fatalf("bad file sent %d requests", n)
	}
}

func heldOut(rows int) (string, map[string]int) {
	var sb strings.Builder
	idx := map[string]int{}
	for i := 0; i < rows; i++ {
		q := fmt.Sprintf("q%d", i)
		idx[q] = i
		sb.WriteString(chatRow("train system", q, fmt.Sprintf("label_%d", i%7)))
	}
	return sb.String(), idx
}

type chatReq struct {
	Model       string                           `json:"model"`
	Messages    []struct{ Role, Content string } `json:"messages"`
	MaxTokens   *int                             `json:"max_tokens"`
	Temperature *float64                         `json:"temperature"`
	Stream      bool                             `json:"stream"`
	// Thinking off, as uli trains; a provider defaults Qwen3.5 to thinking (design 0006 10.13).
	EnableThinking *bool `json:"enable_thinking"`
}

func evalHub(t *testing.T, idx map[string]int, correctBelow int) (*fakeHub, func() []chatReq) {
	f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		if r.URL.Path != "/v1/chat/completions" {
			writeJSON(w, 200, map[string]any{})
			return
		}
		var req chatReq
		_ = json.Unmarshal(body, &req)
		user := req.Messages[len(req.Messages)-1].Content
		i := idx[user]
		answer := "wrong"
		if i/5 < correctBelow {
			answer = fmt.Sprintf("label_%d", i%7)
		}
		writeJSON(w, 200, map[string]any{"choices": []any{map[string]any{"message": map[string]string{"role": "assistant", "content": answer}}}})
	})
	return f, func() []chatReq {
		var out []chatReq
		for _, r := range f.requests() {
			if r.Path == "/v1/chat/completions" {
				var c chatReq
				_ = json.Unmarshal(r.Body, &c)
				out = append(out, c)
			}
		}
		return out
	}
}

func TestHC6(t *testing.T) {
	dir := t.TempDir()
	data, idx := heldOut(500)
	file := writeFile(t, dir, "heldout.chat.jsonl", data)
	sysFile := writeFile(t, dir, "base-system.txt", "base system text\n\nIntents:\n- label_0")

	check := func(reqs []chatReq, withSystem bool) {
		t.Helper()
		if len(reqs) != 100 {
			t.Fatalf("got %d requests, want 100", len(reqs))
		}
		var got []int
		for _, r := range reqs {
			last := r.Messages[len(r.Messages)-1]
			got = append(got, idx[last.Content])
			if last.Role != "user" {
				t.Fatalf("last message role %q", last.Role)
			}
			if withSystem {
				if len(r.Messages) != 2 || r.Messages[0].Role != "system" || r.Messages[0].Content != "base system text\n\nIntents:\n- label_0" {
					t.Fatalf("messages %+v, want system then user", r.Messages)
				}
			} else if len(r.Messages) != 1 {
				t.Fatalf("messages %+v, want the user message only", r.Messages)
			}
			if r.MaxTokens == nil || *r.MaxTokens != 32 {
				t.Fatalf("max_tokens %v, want 32", r.MaxTokens)
			}
			if r.Temperature == nil || *r.Temperature != 0 {
				t.Fatalf("temperature %v, want 0", r.Temperature)
			}
			if r.EnableThinking == nil || *r.EnableThinking {
				t.Fatalf("enable_thinking %v, want false", r.EnableThinking)
			}
			if r.Model != "qwen3.5-9b:banking77" {
				t.Fatalf("model %q", r.Model)
			}
		}
		sort.Ints(got)
		for k, v := range got {
			if v != k*5 {
				t.Fatalf("request %d is for row %d, want %d", k, v, k*5)
			}
		}
	}

	f, reqs := evalHub(t, idx, 60)
	r := runCLI(t, hubEnv(f), "", "eval", "qwen3.5-9b:banking77", file, "--every", "5", "--record", "banking77", "--hub", f.URL)
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	check(reqs(), false)
	if !strings.Contains(r.out, "60.0%") {
		t.Fatalf("stdout lacks the accuracy: %q", r.out)
	}
	var rec *recorded
	for _, q := range f.requests() {
		if q.Path == "/v1/jobs/banking77/eval" {
			q := q
			rec = &q
		}
	}
	if rec == nil || rec.Method != "POST" {
		t.Fatalf("no eval record posted: %+v", f.requests()[len(f.requests())-1])
	}
	var body struct {
		Model          string
		Correct, Total int
	}
	_ = json.Unmarshal(rec.Body, &body)
	if body.Model != "qwen3.5-9b:banking77" || body.Correct != 60 || body.Total != 100 {
		t.Fatalf("recorded %+v", body)
	}

	g, greqs := evalHub(t, idx, 30)
	r = runCLI(t, hubEnv(g), "", "eval", "qwen3.5-9b:banking77", file, "--every", "5", "--system-file", sysFile, "--hub", g.URL)
	if r.code != 0 {
		t.Fatalf("with system file: exit %d, stderr %q", r.code, r.errOut)
	}
	check(greqs(), true)
	for _, q := range g.requests() {
		if strings.HasSuffix(q.Path, "/eval") {
			t.Fatalf("recorded without --record: %s", q.Path)
		}
	}
}

func TestHC7(t *testing.T) {
	f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		w.Header().Set("Uli-Node", "macbook-pro")
		w.Header().Set("Uli-Adapter-Cached", "true")
		writeJSON(w, 200, map[string]any{"choices": []any{map[string]any{"message": map[string]string{"role": "assistant", "content": "card_arrival"}}}})
	})
	r := runCLI(t, hubEnv(f), "hello\n/base hi\n", "chat", "qwen:a", "--hub", f.URL)
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	var reqs []chatReq
	for _, q := range f.requests() {
		if q.Path == "/v1/chat/completions" {
			var c chatReq
			_ = json.Unmarshal(q.Body, &c)
			reqs = append(reqs, c)
		}
	}
	if len(reqs) != 2 {
		t.Fatalf("%d chat requests, want 2", len(reqs))
	}
	for i, want := range []struct{ model, text string }{{"qwen:a", "hello"}, {"qwen", "hi"}} {
		got := reqs[i]
		if got.Model != want.model {
			t.Errorf("request %d model %q, want %q", i, got.Model, want.model)
		}
		if len(got.Messages) != 1 || got.Messages[0].Role != "user" || got.Messages[0].Content != want.text {
			t.Errorf("request %d messages %+v", i, got.Messages)
		}
		if got.Temperature == nil || *got.Temperature != 0 || got.Stream {
			t.Errorf("request %d is not greedy and non-streaming: %+v", i, got)
		}
	}
	if !strings.Contains(r.out, "connected · node macbook-pro · adapter cached") {
		t.Fatalf("stdout lacks the connected line: %q", r.out)
	}
	if !strings.Contains(r.out, "card_arrival") {
		t.Fatalf("stdout lacks the answer: %q", r.out)
	}
}

func TestHC8(t *testing.T) {
	for _, c := range []struct {
		state jobs.State
		code  int
	}{{jobs.Succeeded, 0}, {jobs.Failed, 1}, {jobs.Cancelled, 1}} {
		t.Run(string(c.state), func(t *testing.T) {
			j := baseJob("j-9", "banking77", c.state)
			j.StartedAt = ptrTime(fixedNow.Add(-2 * time.Hour))
			j.EndedAt = ptrTime(fixedNow)
			j.Progress.Percent = 100
			if c.state == jobs.Failed {
				j.Error = "dataset sha256 mismatch"
			}
			f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) {
				switch r.URL.Path {
				case "/v1/jobs/banking77":
					writeJSON(w, 200, j)
				case "/v1/nodes":
					writeJSON(w, 200, []nodeJSON{})
				default:
					http.NotFound(w, r)
				}
			})
			r := runCLI(t, hubEnv(f), "", "watch", "banking77", "--hub", f.URL)
			if r.code != c.code {
				t.Fatalf("exit %d, want %d; stdout %q stderr %q", r.code, c.code, r.out, r.errOut)
			}
			if !strings.Contains(r.out, "banking77") {
				t.Fatalf("stdout names no job: %q", r.out)
			}
		})
	}
}

func TestHC9(t *testing.T) {
	newHub := func() *fakeHub {
		return newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) { writeJSON(w, 200, []any{}) })
	}
	auth := func(f *fakeHub) string {
		reqs := f.requests()
		if len(reqs) == 0 {
			return ""
		}
		return reqs[0].Auth
	}

	f := newHub()
	r := runCLI(t, map[string]string{"ULI_API_KEY": "env-key", "ULI_HUB": f.URL, "HOME": t.TempDir()}, "", "status")
	if r.code != 0 || auth(f) != "Bearer env-key" {
		t.Fatalf("env key: exit %d, auth %q, stderr %q", r.code, auth(f), r.errOut)
	}

	home := t.TempDir()
	if err := os.MkdirAll(filepath.Join(home, ".uli", "hub"), 0o700); err != nil {
		t.Fatal(err)
	}
	writeFile(t, filepath.Join(home, ".uli", "hub"), "api-key", "file-key\n")
	g := newHub()
	r = runCLI(t, map[string]string{"ULI_HUB": g.URL, "HOME": home}, "", "status")
	if r.code != 0 || auth(g) != "Bearer file-key" {
		t.Fatalf("file key: exit %d, auth %q, stderr %q", r.code, auth(g), r.errOut)
	}

	h := newHub()
	r = runCLI(t, map[string]string{"ULI_HUB": h.URL, "HOME": t.TempDir()}, "", "status")
	if r.code != 2 {
		t.Fatalf("no key: exit %d, want 2", r.code)
	}
	if len(h.requests()) != 0 {
		t.Fatalf("no key still sent %d requests", len(h.requests()))
	}
}
