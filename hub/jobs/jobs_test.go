package jobs_test

import (
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"uli/hub/jobs"
	"uli/hub/wire"
)

func TestHJ1_Totals(t *testing.T) {
	defer noPanic(t)
	cases := []struct{ rows, epochs, micro, updates int }{
		{2000, 3, 6000, 1500},
		{10, 1, 10, 3},
		{16, 1, 16, 4},
	}
	for _, c := range cases {
		cfg := jobs.DefaultConfig()
		cfg.Epochs = c.epochs
		cfg.Accumulation = 4
		m, u := jobs.Totals(c.rows, cfg)
		if m != c.micro || u != c.updates {
			t.Errorf("Totals(%d rows, %d epochs) = (%d, %d), want (%d, %d)", c.rows, c.epochs, m, u, c.micro, c.updates)
		}
	}
}

func TestHJ2_Transitions(t *testing.T) {
	defer noPanic(t)
	states := []jobs.State{jobs.Queued, jobs.Training, jobs.Succeeded, jobs.Failed, jobs.Cancelled}
	allowed := map[[2]jobs.State]bool{
		{jobs.Queued, jobs.Training}:    true,
		{jobs.Queued, jobs.Cancelled}:   true,
		{jobs.Training, jobs.Succeeded}: true,
		{jobs.Training, jobs.Failed}:    true,
		{jobs.Training, jobs.Cancelled}: true,
	}
	now := time.Date(2026, 10, 30, 20, 0, 0, 0, time.UTC)
	for _, from := range states {
		for _, to := range states {
			j := &jobs.Job{ID: "j-00000001", Name: "x", State: from, CreatedAt: now.Add(-time.Hour)}
			before := *j
			err := j.To(to, now)
			if allowed[[2]jobs.State{from, to}] {
				if err != nil {
					t.Errorf("%s -> %s: unexpected error %v", from, to, err)
					continue
				}
				if j.State != to {
					t.Errorf("%s -> %s: state is %s", from, to, j.State)
				}
				terminal := to == jobs.Succeeded || to == jobs.Failed || to == jobs.Cancelled
				if terminal && (j.EndedAt == nil || !j.EndedAt.Equal(now)) {
					t.Errorf("%s -> %s: EndedAt = %v, want %v", from, to, j.EndedAt, now)
				}
				continue
			}
			if !errors.Is(err, jobs.ErrTransition) {
				t.Errorf("%s -> %s: error = %v, want ErrTransition", from, to, err)
			}
			if !reflect.DeepEqual(before, *j) {
				t.Errorf("%s -> %s: refused move changed the job", from, to)
			}
		}
	}
}

func row(system, user, assistant string) string {
	s := `{"messages":[`
	if system != "" {
		s += `{"role":"system","content":"` + system + `"},`
	}
	return s + `{"role":"user","content":"` + user + `"},{"role":"assistant","content":"` + assistant + `"}]}`
}

func TestHJ3_ParseDataset(t *testing.T) {
	defer noPanic(t)
	mixed := []byte(row("S", "u1", "a") + "\n" + row("S", "u2", "b") + "\n" + row("", "u3", "a") + "\n")
	d, bad := jobs.ParseDataset(mixed)
	if len(bad) != 0 {
		t.Fatalf("mixed: bad rows %v", bad)
	}
	if d.Rows != 3 || d.Labels != 2 || d.System != "" {
		t.Errorf("mixed: rows %d labels %d system %q, want 3, 2, empty", d.Rows, d.Labels, d.System)
	}
	if d.SHA256 != sum(mixed) || d.Bytes != int64(len(mixed)) {
		t.Errorf("mixed: sha %s bytes %d, want %s %d", d.SHA256, d.Bytes, sum(mixed), len(mixed))
	}

	same := []byte(row("S", "u1", "x") + "\n" + row("S", "u2", "y") + "\n" + row("S", "u3", "z") + "\n")
	d, bad = jobs.ParseDataset(same)
	if len(bad) != 0 {
		t.Fatalf("same: bad rows %v", bad)
	}
	if d.Rows != 3 || d.Labels != 3 || d.System != "S" {
		t.Errorf("same: rows %d labels %d system %q, want 3, 3, S", d.Rows, d.Labels, d.System)
	}
	if d.SHA256 != sum(same) {
		t.Errorf("same: sha %s, want %s", d.SHA256, sum(same))
	}
}

func TestHJ4_BadRows(t *testing.T) {
	defer noPanic(t)
	good := row("", "hello", "greeting")
	cases := []struct {
		name string
		bad  string
	}{
		{"invalid json", `{"messages": [`},
		{"no messages", `{"foo":1}`},
		{"two user messages", `{"messages":[{"role":"user","content":"a"},{"role":"user","content":"b"},{"role":"assistant","content":"c"}]}`},
		{"assistant before user", `{"messages":[{"role":"assistant","content":"c"},{"role":"user","content":"a"}]}`},
		{"system second", `{"messages":[{"role":"user","content":"a"},{"role":"system","content":"s"},{"role":"assistant","content":"c"}]}`},
		{"empty assistant content", `{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":""}]}`},
		{"role tool", `{"messages":[{"role":"user","content":"a"},{"role":"tool","content":"c"}]}`},
		{"content a number", `{"messages":[{"role":"user","content":5},{"role":"assistant","content":"c"}]}`},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			defer noPanic(t)
			_, bad := jobs.ParseDataset([]byte(good + "\n" + c.bad + "\n"))
			if len(bad) != 1 {
				t.Fatalf("bad rows = %v, want exactly one", bad)
			}
			if bad[0].Line != 2 || bad[0].Reason == "" {
				t.Errorf("bad row = %+v, want line 2 with a reason", bad[0])
			}
		})
	}
	t.Run("blank line between rows", func(t *testing.T) {
		defer noPanic(t)
		_, bad := jobs.ParseDataset([]byte(good + "\n\n" + good + "\n"))
		if len(bad) != 1 || bad[0].Line != 2 {
			t.Fatalf("bad rows = %v, want one at line 2", bad)
		}
	})
	t.Run("bad row on a later line", func(t *testing.T) {
		defer noPanic(t)
		_, bad := jobs.ParseDataset([]byte(good + "\n" + good + "\n" + good + "\n" + cases[0].bad + "\n"))
		if len(bad) != 1 || bad[0].Line != 4 {
			t.Fatalf("bad rows = %v, want one at line 4", bad)
		}
	})
	for _, tail := range []string{"\n", ""} {
		t.Run("blank last line "+strings.ReplaceAll(tail, "\n", "newline"), func(t *testing.T) {
			defer noPanic(t)
			d, bad := jobs.ParseDataset([]byte(good + "\n" + good + tail))
			if len(bad) != 0 {
				t.Fatalf("bad rows = %v, want none", bad)
			}
			if d.Rows != 2 {
				t.Errorf("rows = %d, want 2", d.Rows)
			}
		})
	}
}

func TestHJ5_ValidateName(t *testing.T) {
	defer noPanic(t)
	good := []string{"banking77", "a", "a.b-c_d", strings.Repeat("a", 64)}
	bad := []string{"", "-a", "A", "a/b", strings.Repeat("a", 65)}
	for _, n := range good {
		if err := jobs.ValidateName(n); err != nil {
			t.Errorf("ValidateName(%q) = %v, want nil", n, err)
		}
	}
	for _, n := range bad {
		if err := jobs.ValidateName(n); err == nil {
			t.Errorf("ValidateName(%q) = nil, want an error", n)
		}
	}
}

func TestHJ6_ValidateConfig(t *testing.T) {
	defer noPanic(t)
	if err := jobs.ValidateConfig(jobs.DefaultConfig()); err != nil {
		t.Errorf("defaults: %v", err)
	}
	mutate := map[string]func(c *wire.JobConfig){
		"epochs 0":           func(c *wire.JobConfig) { c.Epochs = 0 },
		"decay above epochs": func(c *wire.JobConfig) { c.Epochs = 3; c.DecayEpochs = 4 },
		"rate 0":             func(c *wire.JobConfig) { c.LearningRate = 0 },
		"checkpointEvery 0":  func(c *wire.JobConfig) { c.CheckpointEvery = 0 },
	}
	for name, f := range mutate {
		c := jobs.DefaultConfig()
		f(&c)
		if err := jobs.ValidateConfig(c); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

func TestHJ7_Progress(t *testing.T) {
	defer noPanic(t)
	t0 := time.Date(2026, 10, 30, 20, 0, 0, 0, time.UTC)
	mk := func(anchorUpdates int) *jobs.Job {
		return &jobs.Job{
			ID: "j-00000001", Name: "x", State: jobs.Training,
			Config:   jobs.DefaultConfig(),
			Dataset:  jobs.Dataset{Rows: 2000},
			Totals:   jobs.Work{MicroSteps: 6000, Updates: 1500},
			Anchor:   &jobs.Anchor{At: t0, Updates: anchorUpdates},
			Progress: jobs.Progress{MicroSteps: 2460, Updates: 615},
		}
	}
	j := mk(600)
	if p := j.Percent(); p != 41.0 {
		t.Errorf("Percent = %v, want 41", p)
	}
	if e := j.Epoch(); e != 2 {
		t.Errorf("Epoch = %d, want 2", e)
	}
	eta, ok := j.ETA(t0.Add(150 * time.Second))
	if !ok || eta != 8850*time.Second {
		t.Errorf("ETA = %v, %v, want 8850s, true", eta, ok)
	}
	j = mk(612)
	if eta, ok := j.ETA(t0.Add(150 * time.Second)); ok {
		t.Errorf("ETA with 3 updates since the anchor = %v, true, want none", eta)
	}
}
