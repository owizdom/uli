// Command uli is the hub and its command-line client.
package main

import (
	"net/http"
	"os"
	"time"

	"uli/hub/cli"
)

func main() {
	info, err := os.Stdout.Stat()
	tty := err == nil && info.Mode()&os.ModeCharDevice != 0
	os.Exit(cli.Run(cli.Env{
		Args:   os.Args[1:],
		Stdin:  os.Stdin,
		Stdout: os.Stdout,
		Stderr: os.Stderr,
		Getenv: os.Getenv,
		Now:    time.Now,
		HTTP:   http.DefaultClient,
		TTY:    tty,
	}))
}
