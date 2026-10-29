package cli

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"uli/hub/jobs"
	"uli/hub/routing"
	"uli/hub/wire"
)

var fixedNow = time.Date(2026, 10, 29, 12, 0, 0, 0, time.UTC)

func golden(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func render(t *testing.T, f func() string) (out string) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("render panicked: %v", r)
		}
	}()
	return f()
}

func ptrTime(t time.Time) *time.Time { return &t }
func ptrF(f float64) *float64        { return &f }

func baseJob(id, name string, state jobs.State) jobs.Job {
	return jobs.Job{
		ID: id, Name: name, Base: "qwen3.5-9b", State: state,
		CreatedAt: fixedNow.Add(-10 * time.Hour),
		Config:    jobs.DefaultConfig(),
		Dataset:   jobs.Dataset{Bytes: 421888, Rows: 2000, Labels: 77},
		Totals:    jobs.Work{MicroSteps: 6000, Updates: 1500},
	}
}

func trainingJob() jobs.Job {
	j := baseJob("j-7f3a0c11", "banking77", jobs.Training)
	j.StartedAt = ptrTime(fixedNow.Add(-(2*time.Hour + 51*time.Minute)))
	j.Node = "macbook-pro"
	j.Progress = jobs.Progress{
		MicroSteps: 2460, Updates: 615, Epoch: 2, Percent: 41,
		ElapsedSeconds: 10260, ETASeconds: ptrF(15000),
	}
	n := 615
	j.Losses = make([]float64, n)
	for i := range j.Losses {
		j.Losses[i] = 2.78 - (2.78-0.42)*float64(i)/float64(n-1)
	}
	j.Losses[n-1] = 0.42
	j.Checkpoint = &jobs.Checkpoint{
		Updates: 600, MicroSteps: 2400, Bytes: 196608000,
		At: fixedNow.Add(-3 * time.Minute), WriteSeconds: 0.2,
	}
	return j
}

func macNode() routing.Node {
	return routing.Node{
		Beat: wire.Heartbeat{
			Node: "macbook-pro", Instance: "6c1f3d0e", URL: "http://127.0.0.1:8081", Base: "qwen3.5-9b",
			Adapters: wire.Adapters{Stored: []string{"banking77", "support"}, Resident: []string{"banking77", "support"}, MaxResident: 5},
			Load:     wire.Load{RequestsPerMinute: 12, TrainingShare: 0.42, LongestPieceSeconds: 0.15},
		},
		SeenAt: fixedNow.Add(-2 * time.Second),
	}
}

func TestHC1(t *testing.T) {
	n := macNode()
	got := render(t, func() string { return RenderWatch(trainingJob(), &n, fixedNow) })
	if want := golden(t, "watch-training.txt"); got != want {
		t.Fatalf("watch of a training job differs\n got:\n%s\nwant:\n%s", got, want)
	}
}

func TestHC2(t *testing.T) {
	j := baseJob("j-7f3a0c11", "banking77", jobs.Succeeded)
	j.StartedAt = ptrTime(fixedNow.Add(-8 * time.Hour))
	j.EndedAt = ptrTime(fixedNow.Add(-8*time.Hour + 7*time.Hour + 8*time.Minute))
	j.Node = "macbook-pro"
	j.Progress = jobs.Progress{MicroSteps: 6000, Updates: 1500, Epoch: 3, Percent: 100}
	j.Adapter = &jobs.AdapterInfo{ID: "banking77", Model: "qwen3.5-9b:banking77", Bytes: 64 << 20}
	j.Eval = jobs.Eval{
		Adapter: &jobs.EvalResult{Correct: 456, Total: 500, At: fixedNow},
		Base:    &jobs.EvalResult{Correct: 368, Total: 500, At: fixedNow},
	}
	j.DataDeleted = true
	got := render(t, func() string { return RenderWatch(j, nil, fixedNow) })
	if want := golden(t, "watch-succeeded.txt"); got != want {
		t.Fatalf("watch of a succeeded job differs\n got:\n%s\nwant:\n%s", got, want)
	}
}

func TestHC3(t *testing.T) {
	done := baseJob("j-1", "banking77", jobs.Succeeded)
	done.Progress = jobs.Progress{Updates: 1500, MicroSteps: 6000, Epoch: 3, Percent: 100}
	done.DataDeleted = true
	run := baseJob("j-2", "support", jobs.Training)
	run.Progress = jobs.Progress{Updates: 615, MicroSteps: 2460, Epoch: 2, Percent: 41, ETASeconds: ptrF(18000)}
	gone := baseJob("j-3", "old", jobs.Cancelled)
	gone.Progress = jobs.Progress{Updates: 180, MicroSteps: 720, Epoch: 1, Percent: 12}
	gone.DataDeleted = true
	got := render(t, func() string {
		return RenderStatus([]jobs.Job{done, run, gone}, []routing.Node{macNode()}, fixedNow)
	})
	if want := golden(t, "status.txt"); got != want {
		t.Fatalf("status differs\n got:\n%s\nwant:\n%s", got, want)
	}
}

func TestHC5(t *testing.T) {
	cases := []struct {
		content string
		want    bool
	}{
		{"card_arrival\nmore", true},
		{" card_arrival ", true},
		{"Card_arrival", false},
		{"card_arrival<|im_end|>", false},
	}
	for _, c := range cases {
		got := func() (g bool) {
			defer func() {
				if r := recover(); r != nil {
					t.Errorf("Grade(%q) panicked: %v", c.content, r)
				}
			}()
			return Grade(c.content, "card_arrival")
		}()
		if got != c.want {
			t.Errorf("Grade(%q, card_arrival) = %v, want %v", c.content, got, c.want)
		}
	}
}
