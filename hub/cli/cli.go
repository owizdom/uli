// Package cli implements the uli subcommands and their rendering.
package cli

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"

	"uli/hub/jobs"
	"uli/hub/routing"
)

var errUnimplemented = errors.New("cli: unimplemented")

// Env is everything Run reads from or writes to the process.
type Env struct {
	Args           []string
	Stdin          io.Reader
	Stdout, Stderr io.Writer
	Getenv         func(string) string
	Now            func() time.Time
	HTTP           *http.Client
	TTY            bool
}

// Run runs the subcommand named by env.Args and returns the exit status.
func Run(env Env) int {
	fmt.Fprintln(env.Stderr, "uli:", errUnimplemented)
	return 70
}

// RenderWatch renders one job, and the node holding it when known, for `uli watch`.
func RenderWatch(j jobs.Job, n *routing.Node, now time.Time) string { panic(errUnimplemented) }

// RenderStatus renders every job and node for `uli status`.
func RenderStatus(js []jobs.Job, ns []routing.Node, now time.Time) string { panic(errUnimplemented) }

// Grade reports whether a model's answer content matches the expected label.
func Grade(content, expected string) bool { panic(errUnimplemented) }
