package api_test

import (
	"testing"
	"time"
)

// Design 0007 WP1: GET /v1/jobs/{ref} computes epoch, percent and elapsedSeconds at read time
// for a job in training. This is a regression test for behaviour that already holds
// (hub/api/api.go view), so it is expected to pass before the agent interface lands.
func TestWP1_TrainingJobReportsLiveProgress(t *testing.T) {
	h := newHub(t)
	j := h.train("banking77", 10)

	h.clk.advance(90 * time.Second)
	h.beat("n1", "i1", report(j.ID, "training", 16, 4, 1, 0.5, 0.4, 0.3, 0.2))

	for _, ref := range []string{j.ID, "banking77"} {
		got := h.job(ref)
		if got.State != "training" {
			t.Fatalf("%s: state = %q, want training", ref, got.State)
		}
		if got.Progress.Epoch != 2 {
			t.Errorf("%s: epoch = %d, want 2 (16 micro-steps over 10 rows)", ref, got.Progress.Epoch)
		}
		if got.Progress.Percent <= 0 {
			t.Errorf("%s: percent = %v, want above 0", ref, got.Progress.Percent)
		}
		if got.Progress.ElapsedSeconds < 90 {
			t.Errorf("%s: elapsedSeconds = %v, want at least 90", ref, got.Progress.ElapsedSeconds)
		}
	}
}
