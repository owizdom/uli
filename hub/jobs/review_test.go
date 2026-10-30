package jobs_test

import (
	"testing"

	"uli/hub/jobs"
)

func TestDatasetKeysMatchExactly(t *testing.T) {
	for _, row := range []string{
		`{"MESSAGES":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}]}`,
		`{"messages":[{"ROLE":"user","content":"a"},{"role":"assistant","content":"b"}]}`,
		`{"messages":[{"role":"user","Content":"a"},{"role":"assistant","content":"b"}]}`,
	} {
		if _, bad := jobs.ParseDataset([]byte(row + "\n")); len(bad) == 0 {
			t.Errorf("row accepted: %s", row)
		}
	}
	ok := `{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}]}`
	if _, bad := jobs.ParseDataset([]byte(ok + "\n")); len(bad) != 0 {
		t.Errorf("valid row rejected: %v", bad)
	}
}
