package cli

import (
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEvalAnswersFile(t *testing.T) {
	dir := t.TempDir()
	data, idx := heldOut(10)
	file := writeFile(t, dir, "heldout.jsonl", data)
	f, _ := evalHub(t, idx, 1)
	out := filepath.Join(dir, "answers.jsonl")
	r := runCLI(t, hubEnv(f), "", "eval", "m", file, "--every", "5", "--answers", out, "--hub", f.URL)
	if r.code != 0 || !strings.Contains(r.out, "(1 of 2)") {
		t.Fatalf("code %d out %q err %q", r.code, r.out, r.errOut)
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 2 {
		t.Fatalf("want 2 lines, got %q", b)
	}
	var a [2]evalAnswer
	for i := range lines {
		if err := json.Unmarshal([]byte(lines[i]), &a[i]); err != nil {
			t.Fatal(err)
		}
	}
	if a[0] != (evalAnswer{Index: 0, Query: "q0", Expected: "label_0", Answer: "label_0", Correct: true}) {
		t.Fatalf("first row: %+v", a[0])
	}
	if a[1] != (evalAnswer{Index: 5, Query: "q5", Expected: "label_5", Answer: "wrong"}) {
		t.Fatalf("second row: %+v", a[1])
	}
}

func TestEvalContinuesPastFailedRequest(t *testing.T) {
	dir := t.TempDir()
	data, _ := heldOut(10)
	file := writeFile(t, dir, "heldout.jsonl", data)
	f := newFakeHub(t, func(w http.ResponseWriter, r *http.Request, body []byte) {
		var req chatReq
		_ = json.Unmarshal(body, &req)
		if req.Messages[len(req.Messages)-1].Content == "q0" {
			http.Error(w, "boom", http.StatusBadGateway)
			return
		}
		writeJSON(w, 200, map[string]any{"choices": []any{map[string]any{"message": map[string]string{"role": "assistant", "content": "label_5"}}}})
	})
	out := filepath.Join(dir, "answers.jsonl")
	r := runCLI(t, hubEnv(f), "", "eval", "m", file, "--every", "5", "--answers", out, "--record", "j", "--hub", f.URL)
	if r.code == 0 {
		t.Fatalf("want non-zero exit, out %q", r.out)
	}
	if !strings.Contains(r.out, "(1 of 2)") {
		t.Fatalf("summary line: %q", r.out)
	}
	for _, q := range f.requests() {
		if strings.HasSuffix(q.Path, "/eval") {
			t.Fatalf("a result with failed requests was recorded")
		}
	}
	b, _ := os.ReadFile(out)
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 2 {
		t.Fatalf("want 2 lines, got %q", b)
	}
	var first, second evalAnswer
	_ = json.Unmarshal([]byte(lines[0]), &first)
	_ = json.Unmarshal([]byte(lines[1]), &second)
	if first.Correct || first.Error == "" || !second.Correct || second.Error != "" {
		t.Fatalf("rows: %+v %+v", first, second)
	}
}
