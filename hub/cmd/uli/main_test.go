package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"
)

func TestMain(m *testing.M) {
	if os.Getenv("ULI_TEST_RUN_MAIN") == "1" {
		os.Args = []string{"uli"}
		main()
		return
	}
	os.Exit(m.Run())
}

func TestHC10(t *testing.T) {
	cmd := exec.Command(os.Args[0])
	cmd.Env = append(os.Environ(), "ULI_TEST_RUN_MAIN=1")
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	var exit *exec.ExitError
	if !errors.As(err, &exit) {
		t.Fatalf("expected a nonzero exit, got %v", err)
	}
	if exit.ExitCode() != 2 {
		t.Fatalf("exit %d, want 2; stderr %q", exit.ExitCode(), stderr.String())
	}
	if !strings.Contains(strings.ToLower(stderr.String()), "usage") {
		t.Fatalf("stderr lacks usage: %q", stderr.String())
	}
	if stdout.Len() != 0 {
		t.Fatalf("stdout not empty: %q", stdout.String())
	}
}
