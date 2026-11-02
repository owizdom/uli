package cli

// Acceptance tests MC1 to MC8 of design 0007 (docs/design/0007-agent-interface-and-job-id-guard.md).
//
// The tests need `func NewMCPServer(env Env) *mcp.Server` in package cli (hub/cli/mcp.go). They drive it through
// the SDK's in-memory transport against the fakeHub of commands_test.go.
//
// MC7 (the CLI's existing tests pass unchanged after the D5 refactor) is satisfied by commands_test.go,
// render_test.go and eval_answers_test.go. It has no test of its own.
//
// MC5 runs the real subcommand in a child process: TestMain below re-executes this test binary, which then calls
// Run with the single argument "mcp" over real pipes (the same trick hub/cmd/uli/main_test.go uses). A built
// binary would add a go build to the test run and prove nothing more, since cmd/uli/main.go only wires Run.
//
// JSON names chosen where the design leaves them open (all snake_case; the implementation must match):
//
//	uli_check_dataset  in:  path
//	                   out: rows, labels, bad_row_count, bad_rows[{line, reason}] (first 10), bytes, sha256
//	uli_submit_job     in:  path, base, name, epochs, learning_rate, seed
//	                   out: job_id, name, state, node (empty or absent when still queued)
//	uli_job_status     in:  ref
//	                   out: id, name, state, updates, total_updates, percent, epoch, elapsed_seconds,
//	                        eta_seconds (absent or null when unknown), last_losses (up to 5, oldest first),
//	                        eval {adapter {correct, total}, base {correct, total}} (a side is absent or null when unrecorded),
//	                        adapter_model (when succeeded), error (when failed)
//	uli_list_jobs      in:  none
//	                   out: jobs[{name, id, state, percent}], newest first
//	uli_cancel_job     in:  ref
//	                   out: id, name, state
//	uli_eval           in:  model, path, every, record
//	                   out: correct, total, accuracy (a fraction from 0 to 1), answers_path
//	uli_chat           in:  model, message, system
//	                   out: answer, node, seconds
//	uli_list_nodes     in:  none
//	                   out: nodes[{node, base, live, queue_depth, current_job}] (current_job is the job id, empty or absent when idle)

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"uli/hub/jobs"
	"uli/hub/wire"
)

func TestMain(m *testing.M) {
	if os.Getenv("ULI_TEST_RUN_MCP") == "1" {
		os.Exit(Run(Env{
			Args:   []string{"mcp"},
			Stdin:  os.Stdin,
			Stdout: os.Stdout,
			Stderr: os.Stderr,
			Getenv: os.Getenv,
			Now:    time.Now,
			HTTP:   http.DefaultClient,
		}))
	}
	os.Exit(m.Run())
}

var mcpToolNames = []string{
	"uli_check_dataset", "uli_submit_job", "uli_job_status", "uli_list_jobs",
	"uli_cancel_job", "uli_eval", "uli_chat", "uli_list_nodes",
}

const (
	goodDataset = "testdata/mcp/good.jsonl"
	badDataset  = "testdata/mcp/bad.jsonl"
)

// testMCPEnv is the CLI environment for a server talking to f, with stdout captured so tests can see stray writes.
func testMCPEnv(f *fakeHub, stdout *bytes.Buffer) Env {
	vars := hubEnv(f)
	return Env{
		Stdin:  strings.NewReader(""),
		Stdout: stdout,
		Stderr: io.Discard,
		Getenv: func(k string) string { return vars[k] },
		Now:    func() time.Time { return fixedNow },
		HTTP:   http.DefaultClient,
	}
}

// mcpClient connects an in-memory MCP client to NewMCPServer(env).
func mcpClient(t *testing.T, env Env) *mcp.ClientSession {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	t.Cleanup(cancel)
	st, ct := mcp.NewInMemoryTransports()
	ss, err := NewMCPServer(env).Connect(ctx, st, nil)
	if err != nil {
		t.Fatalf("server connect: %v", err)
	}
	t.Cleanup(func() { _ = ss.Close() })
	cs, err := mcp.NewClient(&mcp.Implementation{Name: "mcp-test", Version: "0"}, nil).Connect(ctx, ct, nil)
	if err != nil {
		t.Fatalf("client connect: %v", err)
	}
	t.Cleanup(func() { _ = cs.Close() })
	return cs
}

// callTool calls a tool and fails the test on a protocol error: every hub or input failure is a tool result.
func callTool(t *testing.T, cs *mcp.ClientSession, name string, args map[string]any) *mcp.CallToolResult {
	t.Helper()
	res, err := cs.CallTool(context.Background(), &mcp.CallToolParams{Name: name, Arguments: args})
	if err != nil {
		t.Fatalf("%s: protocol error, want a tool result: %v", name, err)
	}
	return res
}

func resultText(res *mcp.CallToolResult) string {
	var sb strings.Builder
	for _, c := range res.Content {
		if tc, ok := c.(*mcp.TextContent); ok {
			sb.WriteString(tc.Text)
			sb.WriteString("\n")
		}
	}
	return sb.String()
}

// okResult requires a successful result and returns its structured content as an object.
func okResult(t *testing.T, name string, res *mcp.CallToolResult) map[string]any {
	t.Helper()
	if res.IsError {
		t.Fatalf("%s: isError, text %q", name, resultText(res))
	}
	m, ok := res.StructuredContent.(map[string]any)
	if !ok {
		t.Fatalf("%s: structured content is %T (%v), want an object", name, res.StructuredContent, res.StructuredContent)
	}
	return m
}

func num(t *testing.T, m map[string]any, key string) float64 {
	t.Helper()
	v, ok := m[key].(float64)
	if !ok {
		t.Fatalf("%q is %T (%v) in %v, want a number", key, m[key], m[key], m)
	}
	return v
}

func str(t *testing.T, m map[string]any, key string) string {
	t.Helper()
	v, ok := m[key].(string)
	if !ok {
		t.Fatalf("%q is %T (%v) in %v, want a string", key, m[key], m[key], m)
	}
	return v
}

func list(t *testing.T, m map[string]any, key string) []any {
	t.Helper()
	v, ok := m[key].([]any)
	if !ok {
		t.Fatalf("%q is %T (%v) in %v, want an array", key, m[key], m[key], m)
	}
	return v
}

func obj(t *testing.T, v any) map[string]any {
	t.Helper()
	m, ok := v.(map[string]any)
	if !ok {
		t.Fatalf("%T (%v), want an object", v, v)
	}
	return m
}

func absPath(t *testing.T, rel string) string {
	t.Helper()
	p, err := filepath.Abs(rel)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// sameRequest compares two recorded requests; query values are compared as numbers where both parse as numbers.
func sameRequest(t *testing.T, what string, got, want recorded) {
	t.Helper()
	if got.Method != want.Method || got.Path != want.Path || got.Auth != want.Auth || !bytes.Equal(got.Body, want.Body) {
		t.Fatalf("%s: MCP sent %+v, CLI sent %+v", what, got, want)
	}
	gq, _ := url.ParseQuery(got.Query)
	wq, _ := url.ParseQuery(want.Query)
	if len(gq) != len(wq) {
		t.Fatalf("%s: query %q, CLI sent %q", what, got.Query, want.Query)
	}
	for k, wv := range wq {
		gv := gq[k]
		if len(gv) != 1 || len(wv) != 1 {
			t.Fatalf("%s: query %q, CLI sent %q", what, got.Query, want.Query)
		}
		gf, e1 := strconv.ParseFloat(gv[0], 64)
		wf, e2 := strconv.ParseFloat(wv[0], 64)
		if gv[0] != wv[0] && !(e1 == nil && e2 == nil && gf == wf) {
			t.Fatalf("%s: query %s=%q, CLI sent %q", what, k, gv[0], wv[0])
		}
	}
}

func sameRequests(t *testing.T, what string, got, want []recorded) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: MCP sent %d requests %+v, CLI sent %d %+v", what, len(got), got, len(want), want)
	}
	for i := range got {
		sameRequest(t, fmt.Sprintf("%s request %d", what, i), got[i], want[i])
	}
}

func nonGET(rs []recorded) []recorded {
	var out []recorded
	for _, r := range rs {
		if r.Method != "GET" {
			out = append(out, r)
		}
	}
	return out
}

// jobsHub serves GET /v1/jobs/{id or name} for the given jobs.
func jobsHub(t *testing.T, js ...jobs.Job) *fakeHub {
	return newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) {
		if r.URL.Path == "/v1/jobs" {
			writeJSON(w, 200, js)
			return
		}
		for _, j := range js {
			if r.URL.Path == "/v1/jobs/"+j.ID || r.URL.Path == "/v1/jobs/"+j.Name {
				writeJSON(w, 200, j)
				return
			}
		}
		writeJSON(w, 404, map[string]any{"error": map[string]string{"message": "no such job", "type": "invalid_request_error", "code": "job_not_found"}})
	})
}

func TestMC1(t *testing.T) {
	f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) { http.NotFound(w, r) })
	cs := mcpClient(t, testMCPEnv(f, &bytes.Buffer{}))
	res, err := cs.ListTools(context.Background(), nil)
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]*mcp.Tool{}
	for _, tool := range res.Tools {
		if got[tool.Name] != nil {
			t.Fatalf("tool %s listed twice", tool.Name)
		}
		got[tool.Name] = tool
	}
	if len(res.Tools) != len(mcpToolNames) {
		var names []string
		for _, tool := range res.Tools {
			names = append(names, tool.Name)
		}
		t.Fatalf("tools/list returned %d tools %v, want exactly %v", len(res.Tools), names, mcpToolNames)
	}
	for _, name := range mcpToolNames {
		tool := got[name]
		if tool == nil {
			t.Fatalf("tool %s is missing", name)
		}
		schema, ok := tool.InputSchema.(map[string]any)
		if !ok || schema["type"] != "object" {
			t.Errorf("%s: input schema %v, want a JSON schema of type object", name, tool.InputSchema)
		}
		if tool.Description == "" {
			t.Errorf("%s has no description", name)
		}
	}
	for _, name := range []string{"uli_check_dataset", "uli_job_status", "uli_list_jobs", "uli_list_nodes"} {
		if a := got[name].Annotations; a == nil || !a.ReadOnlyHint {
			t.Errorf("%s: want readOnlyHint true, got %+v", name, a)
		}
	}
	for _, name := range []string{"uli_submit_job", "uli_eval"} {
		if a := got[name].Annotations; a != nil && a.ReadOnlyHint {
			t.Errorf("%s writes to the hub and must not be read-only", name)
		}
	}
	if a := got["uli_cancel_job"].Annotations; a == nil || a.ReadOnlyHint || a.DestructiveHint == nil || !*a.DestructiveHint {
		t.Errorf("uli_cancel_job: want destructiveHint true and not read-only, got %+v", a)
	}
	// Required inputs, so an agent is told what to pass.
	required := map[string][]string{
		"uli_check_dataset": {"path"},
		"uli_submit_job":    {"path", "base", "name"},
		"uli_job_status":    {"ref"},
		"uli_cancel_job":    {"ref"},
		"uli_eval":          {"model", "path"},
		"uli_chat":          {"model", "message"},
	}
	for name, want := range required {
		schema, _ := got[name].InputSchema.(map[string]any)
		props, _ := schema["properties"].(map[string]any)
		req, _ := schema["required"].([]any)
		for _, p := range want {
			if props[p] == nil {
				t.Errorf("%s: input schema has no property %q", name, p)
			}
			found := false
			for _, r := range req {
				found = found || r == p
			}
			if !found {
				t.Errorf("%s: %q is not required in the input schema (required %v)", name, p, req)
			}
		}
	}
}

func TestMC2(t *testing.T) {
	var stdout bytes.Buffer
	t.Cleanup(func() {
		if stdout.Len() != 0 {
			t.Errorf("tool calls wrote to the env's stdout (D3: stdout carries only MCP messages): %q", stdout.String())
		}
	})

	t.Run("check", func(t *testing.T) {
		f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) { http.NotFound(w, r) })
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		path := absPath(t, goodDataset)
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		sum := sha256.Sum256(raw)
		out := okResult(t, "uli_check_dataset", callTool(t, cs, "uli_check_dataset", map[string]any{"path": path}))
		if num(t, out, "rows") != 6 || num(t, out, "labels") != 3 || num(t, out, "bad_row_count") != 0 {
			t.Fatalf("counts: %v", out)
		}
		if num(t, out, "bytes") != float64(len(raw)) || str(t, out, "sha256") != hex.EncodeToString(sum[:]) {
			t.Fatalf("bytes or sha256: %v", out)
		}
		if bad, _ := out["bad_rows"].([]any); len(bad) != 0 {
			t.Fatalf("bad_rows: %v", out["bad_rows"])
		}
		if n := len(f.requests()); n != 0 {
			t.Fatalf("check is local, hub saw %d requests", n)
		}
	})

	t.Run("submit", func(t *testing.T) {
		path := absPath(t, goodDataset)
		args := map[string]any{"path": path, "base": "qwen3.5-9b", "name": "banking77", "epochs": 1, "learning_rate": 0.0002, "seed": 7}

		ref := submitHub(t)
		cliRes := runCLI(t, hubEnv(ref), "", "submit", path, "--base", "qwen3.5-9b", "--name", "banking77",
			"--epochs", "1", "--learning-rate", "0.0002", "--seed", "7", "--hub", ref.URL)
		if cliRes.code != 0 {
			t.Fatalf("CLI: %+v", cliRes)
		}

		f := submitHub(t)
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		out := okResult(t, "uli_submit_job", callTool(t, cs, "uli_submit_job", args))
		if str(t, out, "job_id") != "j-7f3a0c11" || str(t, out, "name") != "banking77" || str(t, out, "state") != "training" || str(t, out, "node") != "macbook-pro" {
			t.Fatalf("submit output: %v", out)
		}
		got, want := nonGET(f.requests()), nonGET(ref.requests())
		if len(want) != 1 {
			t.Fatalf("CLI sent %d writes, expected one upload: %+v", len(want), want)
		}
		sameRequests(t, "submit", got, want)
		raw, _ := os.ReadFile(path)
		if !bytes.Equal(got[0].Body, raw) {
			t.Fatalf("the upload is not the raw dataset file")
		}
	})

	statusCases := []struct {
		name  string
		job   jobs.Job
		check func(t *testing.T, out map[string]any)
	}{
		{"queued", baseJob("j-7f3a0c11", "banking77", jobs.Queued), func(t *testing.T, out map[string]any) {
			if str(t, out, "state") != "queued" || num(t, out, "updates") != 0 || num(t, out, "total_updates") != 1500 {
				t.Fatalf("queued: %v", out)
			}
			if v, present := out["eta_seconds"]; present && v != nil {
				t.Fatalf("queued job has eta_seconds %v", v)
			}
		}},
		{"training", trainingJob(), func(t *testing.T, out map[string]any) {
			if str(t, out, "state") != "training" || str(t, out, "id") != "j-7f3a0c11" || str(t, out, "name") != "banking77" {
				t.Fatalf("training identity: %v", out)
			}
			if num(t, out, "updates") != 615 || num(t, out, "total_updates") != 1500 || num(t, out, "percent") != 41 ||
				num(t, out, "epoch") != 2 || num(t, out, "elapsed_seconds") != 10260 || num(t, out, "eta_seconds") != 15000 {
				t.Fatalf("training progress: %v", out)
			}
			losses := list(t, out, "last_losses")
			j := trainingJob()
			want := j.Losses[len(j.Losses)-5:]
			if len(losses) != 5 {
				t.Fatalf("last_losses: %v, want the last 5", losses)
			}
			for i, l := range losses {
				if f, ok := l.(float64); !ok || f != want[i] {
					t.Fatalf("last_losses[%d] = %v, want %v (oldest first)", i, l, want[i])
				}
			}
		}},
		{"succeeded", func() jobs.Job {
			j := trainingJob()
			j.State = jobs.Succeeded
			j.Progress.Percent = 100
			j.Adapter = &jobs.AdapterInfo{ID: "banking77", Model: "qwen3.5-9b:banking77"}
			j.Eval = jobs.Eval{Adapter: &jobs.EvalResult{Correct: 87, Total: 100}, Base: &jobs.EvalResult{Correct: 60, Total: 100}}
			return j
		}(), func(t *testing.T, out map[string]any) {
			if str(t, out, "state") != "succeeded" || str(t, out, "adapter_model") != "qwen3.5-9b:banking77" {
				t.Fatalf("succeeded: %v", out)
			}
			ev := obj(t, out["eval"])
			a, b := obj(t, ev["adapter"]), obj(t, ev["base"])
			if num(t, a, "correct") != 87 || num(t, a, "total") != 100 || num(t, b, "correct") != 60 || num(t, b, "total") != 100 {
				t.Fatalf("eval: %v", ev)
			}
		}},
		{"failed", func() jobs.Job {
			j := trainingJob()
			j.State = jobs.Failed
			j.Error = "node ran out of memory"
			return j
		}(), func(t *testing.T, out map[string]any) {
			if str(t, out, "state") != "failed" || str(t, out, "error") != "node ran out of memory" {
				t.Fatalf("failed: %v", out)
			}
		}},
	}
	for _, c := range statusCases {
		t.Run("status/"+c.name, func(t *testing.T) {
			f := jobsHub(t, c.job)
			cs := mcpClient(t, testMCPEnv(f, &stdout))
			for _, ref := range []string{c.job.ID, c.job.Name} {
				out := okResult(t, "uli_job_status", callTool(t, cs, "uli_job_status", map[string]any{"ref": ref}))
				c.check(t, out)
			}
			rs := f.requests()
			if len(rs) != 2 || rs[0].Method != "GET" || rs[0].Path != "/v1/jobs/"+c.job.ID || rs[1].Path != "/v1/jobs/"+c.job.Name ||
				rs[0].Auth != "Bearer k-test" {
				t.Fatalf("hub requests: %+v", rs)
			}
		})
	}

	t.Run("list", func(t *testing.T) {
		older := baseJob("j-00000001", "alpha", jobs.Succeeded)
		older.Progress.Percent = 100
		newer := trainingJob()
		newer.ID, newer.Name = "j-00000002", "beta"
		newer.CreatedAt = fixedNow.Add(-time.Hour)
		f := jobsHub(t, older, newer) // the hub lists oldest first
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		out := okResult(t, "uli_list_jobs", callTool(t, cs, "uli_list_jobs", nil))
		rows := list(t, out, "jobs")
		if len(rows) != 2 {
			t.Fatalf("jobs: %v", rows)
		}
		first, second := obj(t, rows[0]), obj(t, rows[1])
		if str(t, first, "name") != "beta" || str(t, first, "id") != "j-00000002" || str(t, first, "state") != "training" || num(t, first, "percent") != 41 {
			t.Fatalf("newest first: %v", first)
		}
		if str(t, second, "name") != "alpha" || str(t, second, "state") != "succeeded" || num(t, second, "percent") != 100 {
			t.Fatalf("second: %v", second)
		}
	})

	t.Run("nodes", func(t *testing.T) {
		busy := macNode()
		busy.Beat.Node = "studio"
		busy.Beat.QueueDepth = 3
		busy.Beat.Job = &wire.NodeJob{ID: "j-7f3a0c11", Phase: "training"}
		f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) {
			if r.URL.Path == "/v1/nodes" {
				writeJSON(w, 200, []nodeJSON{{macNode(), true}, {busy, false}})
				return
			}
			http.NotFound(w, r)
		})
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		out := okResult(t, "uli_list_nodes", callTool(t, cs, "uli_list_nodes", nil))
		rows := list(t, out, "nodes")
		if len(rows) != 2 {
			t.Fatalf("nodes: %v", rows)
		}
		byName := map[string]map[string]any{}
		for _, r := range rows {
			m := obj(t, r)
			byName[str(t, m, "node")] = m
		}
		mac, studio := byName["macbook-pro"], byName["studio"]
		if mac == nil || studio == nil {
			t.Fatalf("nodes by name: %v", byName)
		}
		if str(t, mac, "base") != "qwen3.5-9b" || mac["live"] != true || num(t, mac, "queue_depth") != 0 {
			t.Fatalf("macbook-pro: %v", mac)
		}
		if cj, _ := mac["current_job"].(string); cj != "" {
			t.Fatalf("idle node has current_job %q", cj)
		}
		if studio["live"] != false || num(t, studio, "queue_depth") != 3 || str(t, studio, "current_job") != "j-7f3a0c11" {
			t.Fatalf("studio: %v", studio)
		}
	})

	t.Run("cancel", func(t *testing.T) {
		cancelled := trainingJob()
		cancelled.State = jobs.Cancelled
		handler := func(w http.ResponseWriter, r *http.Request, _ []byte) {
			if r.Method == "POST" && r.URL.Path == "/v1/jobs/banking77/cancel" {
				writeJSON(w, 200, cancelled)
				return
			}
			http.NotFound(w, r)
		}
		ref := newFakeHub(t, handler)
		if r := runCLI(t, hubEnv(ref), "", "cancel", "banking77", "--hub", ref.URL); r.code != 0 {
			t.Fatalf("CLI: %+v", r)
		}
		f := newFakeHub(t, handler)
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		out := okResult(t, "uli_cancel_job", callTool(t, cs, "uli_cancel_job", map[string]any{"ref": "banking77"}))
		if str(t, out, "state") != "cancelled" || str(t, out, "id") != "j-7f3a0c11" || str(t, out, "name") != "banking77" {
			t.Fatalf("cancel output: %v", out)
		}
		sameRequests(t, "cancel", f.requests(), ref.requests())
	})

	t.Run("eval", func(t *testing.T) {
		dir := t.TempDir()
		data, idx := heldOut(10)
		file := writeFile(t, dir, "heldout.jsonl", data)

		ref, _ := evalHub(t, idx, 1)
		cliAnswers := filepath.Join(dir, "cli-answers.jsonl")
		if r := runCLI(t, hubEnv(ref), "", "eval", "m", file, "--record", "j-7f3a0c11", "--answers", cliAnswers, "--hub", ref.URL); r.code != 0 {
			t.Fatalf("CLI: %+v", r)
		}

		f, _ := evalHub(t, idx, 1)
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		out := okResult(t, "uli_eval", callTool(t, cs, "uli_eval", map[string]any{"model": "m", "path": file, "record": "j-7f3a0c11"}))
		if num(t, out, "correct") != 1 || num(t, out, "total") != 2 || num(t, out, "accuracy") != 0.5 {
			t.Fatalf("eval output: %v", out)
		}
		sameRequests(t, "eval", f.requests(), ref.requests())
		rs := f.requests()
		if last := rs[len(rs)-1]; last.Method != "POST" || last.Path != "/v1/jobs/j-7f3a0c11/eval" {
			t.Fatalf("record did not post the result last: %+v", last)
		}

		answersPath := str(t, out, "answers_path")
		b, err := os.ReadFile(answersPath)
		if err != nil {
			t.Fatalf("answers_path: %v", err)
		}
		want, _ := os.ReadFile(cliAnswers)
		if !bytes.Equal(b, want) {
			t.Fatalf("answers file differs from the CLI's:\nMCP %q\nCLI %q", b, want)
		}
		var a evalAnswer
		if err := json.Unmarshal([]byte(strings.SplitN(string(b), "\n", 2)[0]), &a); err != nil || a != (evalAnswer{Index: 0, Query: "q0", Expected: "label_0", Answer: "label_0", Correct: true}) {
			t.Fatalf("first answer line %q: %+v %v", b, a, err)
		}
	})

	t.Run("eval/every and no record", func(t *testing.T) {
		dir := t.TempDir()
		data, idx := heldOut(10)
		file := writeFile(t, dir, "heldout.jsonl", data)
		f, chats := evalHub(t, idx, 99)
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		out := okResult(t, "uli_eval", callTool(t, cs, "uli_eval", map[string]any{"model": "m", "path": file, "every": 2}))
		if num(t, out, "total") != 5 || num(t, out, "correct") != 5 || num(t, out, "accuracy") != 1 || len(chats()) != 5 {
			t.Fatalf("every=2: %v with %d chat requests", out, len(chats()))
		}
		for _, r := range f.requests() {
			if strings.HasSuffix(r.Path, "/eval") {
				t.Fatalf("no record was asked for, hub saw %+v", r)
			}
		}
	})

	t.Run("chat", func(t *testing.T) {
		handler := func(w http.ResponseWriter, r *http.Request, _ []byte) {
			if r.URL.Path == "/v1/chat/completions" {
				w.Header().Set("Uli-Node", "macbook-pro")
				writeJSON(w, 200, map[string]any{"choices": []any{map[string]any{"message": map[string]string{"role": "assistant", "content": "card_arrival"}}}})
				return
			}
			http.NotFound(w, r)
		}
		const model = "qwen3.5-9b:banking77"
		ref := newFakeHub(t, handler)
		if r := runCLI(t, hubEnv(ref), "where is my card\n", "chat", model, "--hub", ref.URL); r.code != 0 {
			t.Fatalf("CLI: %+v", r)
		}

		f := newFakeHub(t, handler)
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		out := okResult(t, "uli_chat", callTool(t, cs, "uli_chat", map[string]any{"model": model, "message": "where is my card"}))
		if str(t, out, "answer") != "card_arrival" || str(t, out, "node") != "macbook-pro" {
			t.Fatalf("chat output: %v", out)
		}
		if s := num(t, out, "seconds"); s < 0 || s > 30 {
			t.Fatalf("seconds %v", s)
		}
		sameRequests(t, "chat", f.requests(), ref.requests())

		// With a system message it goes first.
		out = okResult(t, "uli_chat", callTool(t, cs, "uli_chat", map[string]any{"model": model, "message": "where is my card", "system": "classify"}))
		if str(t, out, "answer") != "card_arrival" {
			t.Fatalf("chat with system: %v", out)
		}
		rs := f.requests()
		var req chatReq
		if err := json.Unmarshal(rs[len(rs)-1].Body, &req); err != nil {
			t.Fatal(err)
		}
		if len(req.Messages) != 2 || req.Messages[0].Role != "system" || req.Messages[0].Content != "classify" ||
			req.Messages[1].Role != "user" || req.Messages[1].Content != "where is my card" {
			t.Fatalf("messages: %+v", req.Messages)
		}
		if req.EnableThinking == nil || *req.EnableThinking || req.Stream || req.Model != model {
			t.Fatalf("request must keep thinking off, no streaming, the model: %+v", req)
		}
	})
}

func TestMC3(t *testing.T) {
	good := absPath(t, goodDataset)
	cases := []struct {
		code   string
		status int
		tool   string
		args   map[string]any
	}{
		{"invalid_dataset", 400, "uli_submit_job", map[string]any{"path": good, "base": "qwen3.5-9b", "name": "banking77"}},
		{"invalid_name", 400, "uli_submit_job", map[string]any{"path": good, "base": "qwen3.5-9b", "name": "Bad Name"}},
		{"name_taken", 409, "uli_submit_job", map[string]any{"path": good, "base": "qwen3.5-9b", "name": "banking77"}},
		{"job_not_found", 404, "uli_job_status", map[string]any{"ref": "nope"}},
		{"job_finished", 409, "uli_cancel_job", map[string]any{"ref": "banking77"}},
		{"no_node_for_model", 503, "uli_chat", map[string]any{"model": "qwen3.5-9b:banking77", "message": "hi"}},
		{"node_unreachable", 502, "uli_chat", map[string]any{"model": "qwen3.5-9b:banking77", "message": "hi"}},
		{"unauthorized", 401, "uli_list_nodes", nil},
	}
	for _, c := range cases {
		t.Run(c.code, func(t *testing.T) {
			message := "hub refused: " + strings.ReplaceAll(c.code, "_", " ") + " (fixture)"
			f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) {
				writeJSON(w, c.status, map[string]any{"error": map[string]string{"message": message, "type": "invalid_request_error", "code": c.code}})
			})
			cs := mcpClient(t, testMCPEnv(f, &bytes.Buffer{}))
			res := callTool(t, cs, c.tool, c.args) // callTool fails on a protocol error
			if !res.IsError {
				t.Fatalf("%s: want isError, got %v", c.tool, res.StructuredContent)
			}
			text := resultText(res)
			if !strings.Contains(text, c.code) || !strings.Contains(text, message) {
				t.Fatalf("error text %q lacks the code %q or the hub's message %q", text, c.code, message)
			}
			if len(f.requests()) == 0 {
				t.Fatalf("the hub was never contacted, so the error cannot be the hub's")
			}
		})
	}
}

// R7-F1: when every graded row fails with a hub error, uli_eval must surface the hub's code and message.
func TestMC3Eval(t *testing.T) {
	for _, c := range []struct {
		code   string
		status int
	}{{"unauthorized", 401}, {"no_node_for_model", 503}, {"node_unreachable", 502}} {
		t.Run(c.code, func(t *testing.T) {
			message := "hub refused: " + strings.ReplaceAll(c.code, "_", " ") + " (fixture)"
			f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) {
				writeJSON(w, c.status, map[string]any{"error": map[string]string{"message": message, "type": "invalid_request_error", "code": c.code}})
			})
			data, _ := heldOut(4)
			file := writeFile(t, t.TempDir(), "heldout.jsonl", data)
			cs := mcpClient(t, testMCPEnv(f, &bytes.Buffer{}))
			res := callTool(t, cs, "uli_eval", map[string]any{"model": "m", "path": file})
			if !res.IsError {
				t.Fatalf("want isError, got %v", res.StructuredContent)
			}
			text := resultText(res)
			if !strings.Contains(text, c.code) || !strings.Contains(text, message) {
				t.Fatalf("error text %q lacks the code %q or the hub's message %q", text, c.code, message)
			}
		})
	}
}

// R7-F2: the MCP path hands tools an env whose Stdout is never the process stdout; writes go to Stderr.
// The implementer adds `func mcpEnv(env Env) Env` (the old test helper was renamed testMCPEnv).
func TestMC2Stdout(t *testing.T) {
	var out, errb bytes.Buffer
	orig := Env{Stdout: &out, Stderr: &errb}
	got := mcpEnv(orig)
	if got.Stdout == nil {
		t.Fatalf("mcpEnv Stdout is nil, want a writer that is not the original")
	}
	if got.Stdout == io.Writer(&out) {
		t.Fatalf("mcpEnv kept env.Stdout; tools could corrupt the MCP stream")
	}
	if _, err := fmt.Fprint(got.Stdout, "stray"); err != nil {
		t.Fatal(err)
	}
	if out.Len() != 0 {
		t.Fatalf("a write to the MCP env's Stdout reached the original stdout: %q", out.String())
	}
	if errb.String() != "stray" {
		t.Fatalf("a write to the MCP env's Stdout must go to env.Stderr, got stderr %q", errb.String())
	}
}

func TestMC4(t *testing.T) {
	f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) {
		t.Errorf("the hub was contacted: %s %s", r.Method, r.URL.Path)
		http.NotFound(w, r)
	})
	cs := mcpClient(t, testMCPEnv(f, &bytes.Buffer{})) // the env has a key, so a refusal is not a key error
	path := absPath(t, badDataset)
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(raw)

	out := okResult(t, "uli_check_dataset", callTool(t, cs, "uli_check_dataset", map[string]any{"path": path}))
	if num(t, out, "rows") != 2 || num(t, out, "bad_row_count") != 12 || num(t, out, "bytes") != float64(len(raw)) || str(t, out, "sha256") != hex.EncodeToString(sum[:]) {
		t.Fatalf("check output: %v", out)
	}
	bad := list(t, out, "bad_rows")
	if len(bad) != 10 {
		t.Fatalf("bad_rows lists %d, want the first 10", len(bad))
	}
	for i, b := range bad {
		m := obj(t, b)
		if num(t, m, "line") != float64(i+3) || str(t, m, "reason") == "" {
			t.Fatalf("bad_rows[%d] = %v, want line %d and a reason", i, m, i+3)
		}
	}

	res := callTool(t, cs, "uli_submit_job", map[string]any{"path": path, "base": "qwen3.5-9b", "name": "banking77"})
	if !res.IsError {
		t.Fatalf("submit of a dataset with bad rows must be refused, got %v", res.StructuredContent)
	}
	if text := resultText(res); !strings.Contains(text, "bad row") || !strings.Contains(text, "nothing uploaded") {
		t.Fatalf("refusal text %q", text)
	}
	if n := len(f.requests()); n != 0 {
		t.Fatalf("hub saw %d requests", n)
	}
}

func TestMC5(t *testing.T) {
	cmd := exec.Command(os.Args[0])
	cmd.Env = append(os.Environ(), "ULI_TEST_RUN_MCP=1", "ULI_API_KEY=", "HOME=/nonexistent")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = cmd.Process.Kill() })

	lines := make(chan string, 64)
	go func() {
		sc := bufio.NewScanner(stdoutPipe)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			lines <- sc.Text()
		}
		close(lines)
	}()
	var all []string
	next := func(what string) string {
		select {
		case l, ok := <-lines:
			if !ok {
				t.Fatalf("stdout closed before the %s; stdout %q stderr %q", what, all, stderr.String())
			}
			all = append(all, l)
			return l
		case <-time.After(15 * time.Second):
			t.Fatalf("no %s within 15 s; stdout %q stderr %q", what, all, stderr.String())
			return ""
		}
	}
	send := func(s string) {
		if _, err := io.WriteString(stdin, s+"\n"); err != nil {
			t.Fatalf("writing to uli mcp: %v; stderr %q", err, stderr.String())
		}
	}

	send(`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"mc5","version":"0"}}}`)
	initReply := next("initialize reply")
	send(`{"jsonrpc":"2.0","method":"notifications/initialized"}`)
	send(`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`)
	listReply := next("tools/list reply")
	_ = stdin.Close()
	if err := cmd.Wait(); err != nil {
		t.Logf("uli mcp exit: %v", err) // an exit on EOF is expected; stdout is what is judged
	}
	for l := range lines {
		all = append(all, l)
	}

	for i, l := range all {
		var msg struct {
			JSONRPC string `json:"jsonrpc"`
		}
		if err := json.Unmarshal([]byte(l), &msg); err != nil || msg.JSONRPC != "2.0" {
			t.Fatalf("stdout line %d is not a JSON-RPC message: %q (err %v)", i+1, l, err)
		}
	}
	var ir struct {
		ID     int `json:"id"`
		Result struct {
			ServerInfo struct{ Name string } `json:"serverInfo"`
		} `json:"result"`
	}
	if err := json.Unmarshal([]byte(initReply), &ir); err != nil || ir.ID != 1 || ir.Result.ServerInfo.Name == "" {
		t.Fatalf("initialize reply: %q (err %v)", initReply, err)
	}
	var lr struct {
		ID     int `json:"id"`
		Result struct {
			Tools []struct{ Name string } `json:"tools"`
		} `json:"result"`
	}
	if err := json.Unmarshal([]byte(listReply), &lr); err != nil || lr.ID != 2 {
		t.Fatalf("tools/list reply: %q (err %v)", listReply, err)
	}
	var names []string
	for _, tool := range lr.Result.Tools {
		names = append(names, tool.Name)
	}
	if !reflect.DeepEqual(sortedCopy(names), sortedCopy(mcpToolNames)) {
		t.Fatalf("tools/list names %v, want %v", names, mcpToolNames)
	}
}

func sortedCopy(s []string) []string {
	out := append([]string(nil), s...)
	for i := range out {
		for j := i + 1; j < len(out); j++ {
			if out[j] < out[i] {
				out[i], out[j] = out[j], out[i]
			}
		}
	}
	return out
}

func TestMC6(t *testing.T) {
	f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, _ []byte) {
		t.Errorf("the hub was contacted without a key: %s %s", r.Method, r.URL.Path)
		http.NotFound(w, r)
	})
	vars := map[string]string{"ULI_HUB": f.URL, "HOME": "/nonexistent"} // no ULI_API_KEY and no ~/.uli/hub/api-key
	env := Env{
		Stdin: strings.NewReader(""), Stdout: &bytes.Buffer{}, Stderr: io.Discard,
		Getenv: func(k string) string { return vars[k] },
		Now:    func() time.Time { return fixedNow }, HTTP: http.DefaultClient,
	}
	cs := mcpClient(t, env)
	good := absPath(t, goodDataset)
	calls := []struct {
		tool string
		args map[string]any
	}{
		{"uli_submit_job", map[string]any{"path": good, "base": "qwen3.5-9b", "name": "banking77"}},
		{"uli_job_status", map[string]any{"ref": "banking77"}},
		{"uli_list_jobs", nil},
		{"uli_cancel_job", map[string]any{"ref": "banking77"}},
		{"uli_eval", map[string]any{"model": "m", "path": good}},
		{"uli_chat", map[string]any{"model": "m", "message": "hi"}},
		{"uli_list_nodes", nil},
	}
	for _, c := range calls {
		t.Run(c.tool, func(t *testing.T) {
			res := callTool(t, cs, c.tool, c.args)
			if !res.IsError {
				t.Fatalf("want isError without a key, got %v", res.StructuredContent)
			}
			text := resultText(res)
			if !strings.Contains(text, "ULI_API_KEY") || !strings.Contains(text, "~/.uli/hub/api-key") {
				t.Fatalf("error text %q must name both key sources", text)
			}
		})
	}
	t.Run("uli_check_dataset needs no key", func(t *testing.T) {
		okResult(t, "uli_check_dataset", callTool(t, cs, "uli_check_dataset", map[string]any{"path": good}))
	})
	if n := len(f.requests()); n != 0 {
		t.Fatalf("hub saw %d requests", n)
	}
}

// frontmatter splits a SKILL.md into its simple key: value pairs and the body. Values may be quoted, or continue
// on indented lines (a folded block); that covers the Agent Skills format without a YAML dependency.
func frontmatter(t *testing.T, doc string) (map[string]string, string) {
	t.Helper()
	rest, ok := strings.CutPrefix(doc, "---\n")
	if !ok {
		t.Fatalf("SKILL.md does not start with a --- frontmatter line")
	}
	head, body, ok := strings.Cut(rest, "\n---\n")
	if !ok {
		t.Fatalf("SKILL.md frontmatter has no closing --- line")
	}
	fields := map[string]string{}
	key := ""
	for _, line := range strings.Split(head, "\n") {
		if strings.HasPrefix(line, " ") || strings.HasPrefix(line, "\t") {
			if key == "" {
				t.Fatalf("indented frontmatter line before any key: %q", line)
			}
			fields[key] += " " + strings.TrimSpace(line)
			continue
		}
		k, v, ok := strings.Cut(line, ":")
		if !ok {
			t.Fatalf("frontmatter line %q is not key: value", line)
		}
		key = strings.TrimSpace(k)
		v = strings.TrimSpace(v)
		if v == ">" || v == "|" || v == ">-" || v == "|-" {
			v = ""
		}
		fields[key] = v
	}
	for k, v := range fields {
		v = strings.TrimSpace(v)
		if len(v) >= 2 && (v[0] == '"' && v[len(v)-1] == '"' || v[0] == '\'' && v[len(v)-1] == '\'') {
			v = v[1 : len(v)-1]
		}
		fields[k] = v
	}
	return fields, body
}

func TestMC8(t *testing.T) {
	path := filepath.Join("..", "..", "skills", "uli", "SKILL.md") // the repo root is two levels above hub/cli
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	fields, body := frontmatter(t, string(b))
	if fields["name"] != "uli" {
		t.Errorf("name %q, want uli", fields["name"])
	}
	desc := fields["description"]
	if desc == "" {
		t.Errorf("description is empty")
	}
	if n := len([]rune(desc)); n > 1024 {
		t.Errorf("description is %d characters, want at most 1024", n)
	}
	for _, name := range mcpToolNames {
		if !strings.Contains(body, name) {
			t.Errorf("SKILL.md does not name %s", name)
		}
	}
	// R7-F3: the error text is "hub error <code>: <message>", so the skill must say it contains that, not that it starts with it.
	if !strings.Contains(body, "hub error <code>") {
		t.Errorf("SKILL.md does not describe the error text as containing `hub error <code>: <message>`")
	}
	if strings.Contains(strings.ToLower(body), "starts with") {
		t.Errorf("SKILL.md says a tool error \"starts with\"; the text only contains hub error <code>: <message>")
	}
}

// EV1 of design 0008: uli_eval takes an optional system text, sent before each row.
func TestEV1(t *testing.T) {
	dir := t.TempDir()
	data, idx := heldOut(10)
	file := writeFile(t, dir, "heldout.jsonl", data)
	var stdout bytes.Buffer

	t.Run("with system", func(t *testing.T) {
		f, chats := evalHub(t, idx, 99)
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		okResult(t, "uli_eval", callTool(t, cs, "uli_eval", map[string]any{"model": "m", "path": file, "system": "pick one of: a, b, c"}))
		got := chats()
		if len(got) != 2 {
			t.Fatalf("%d chat requests, want 2", len(got))
		}
		for i, c := range got {
			if len(c.Messages) != 2 || c.Messages[0].Role != "system" || c.Messages[0].Content != "pick one of: a, b, c" || c.Messages[1].Role != "user" {
				t.Fatalf("request %d messages = %+v, want the system text then the user row", i, c.Messages)
			}
		}
	})

	t.Run("without system", func(t *testing.T) {
		f, chats := evalHub(t, idx, 99)
		cs := mcpClient(t, testMCPEnv(f, &stdout))
		okResult(t, "uli_eval", callTool(t, cs, "uli_eval", map[string]any{"model": "m", "path": file}))
		got := chats()
		if len(got) != 2 {
			t.Fatalf("%d chat requests, want 2", len(got))
		}
		for i, c := range got {
			if len(c.Messages) != 1 || c.Messages[0].Role != "user" {
				t.Fatalf("request %d messages = %+v, want the user row only, as today", i, c.Messages)
			}
		}
	})
}

// SK1 of design 0008: the skill names the system input and says to give the base the label list.
func TestSK1(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("..", "..", "skills", "uli", "SKILL.md"))
	if err != nil {
		t.Fatal(err)
	}
	body := string(b)
	if !strings.Contains(body, "`system`") {
		t.Errorf("SKILL.md does not name the `system` input of uli_eval")
	}
	lower := strings.ToLower(body)
	if !strings.Contains(lower, "label list") {
		t.Errorf("SKILL.md does not mention the label list")
	}
	// The instruction must tie the label list to the base eval: the two appear in one paragraph.
	ok := false
	for _, para := range strings.Split(lower, "\n\n") {
		if strings.Contains(para, "label list") && strings.Contains(para, "base") && strings.Contains(para, "system") {
			ok = true
		}
	}
	if !ok {
		t.Errorf("no paragraph of SKILL.md tells the agent to give the base the label list as the system text")
	}
}
