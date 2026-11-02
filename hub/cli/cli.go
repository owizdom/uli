// Package cli implements the uli subcommands and their rendering.
package cli

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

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

// Exit statuses: success, a failed request or a job that did not succeed, and misuse.
const (
	exitOK    = 0
	exitFail  = 1
	exitUsage = 2
)

const usageText = `usage: uli COMMAND [flags]

commands:
  hub [--addr A] [--dir D]
  submit FILE --base B --name N [--epochs N] [--decay-epochs N] [--learning-rate R] [--seed N] [--checkpoint-every N]
  watch REF
  status
  chat MODEL
  cancel REF
  eval MODEL FILE [--every N] [--system-file F] [--record REF]
  tester add|list|revoke [NAME] --dir D
  stats --dir D [--from DATE] [--to DATE] [--format table|json|csv] [--daily]
  mcp   serve the tools of the commands above to an agent over stdio (MCP)

every command except hub takes --hub URL (default $ULI_HUB or http://127.0.0.1:8080)
`

// usageError marks a mistake in the command line; it exits with status 2.
type usageError struct{ msg string }

func (e usageError) Error() string { return e.msg }

// Run runs the subcommand named by env.Args and returns the exit status.
func Run(env Env) int {
	if len(env.Args) == 0 {
		fmt.Fprint(env.Stderr, usageText)
		return exitUsage
	}
	cmd, args := env.Args[0], env.Args[1:]
	var err error
	switch cmd {
	case "hub":
		err = runHub(env, args)
	case "submit":
		err = runSubmit(env, args)
	case "watch":
		err = runWatch(env, args)
	case "status":
		err = runStatus(env, args)
	case "chat":
		err = runChat(env, args)
	case "cancel":
		err = runCancel(env, args)
	case "eval":
		err = runEval(env, args)
	case "tester":
		err = runTester(env, args)
	case "mcp":
		err = runMCP(env, args)
	case "stats":
		err = cmdStats(env, args)
	case "help", "-h", "--help":
		fmt.Fprint(env.Stdout, usageText)
		return exitOK
	default:
		fmt.Fprintf(env.Stderr, "uli: unknown command %q\n%s", cmd, usageText)
		return exitUsage
	}
	var ue usageError
	switch {
	case err == nil:
		return exitOK
	case errors.Is(err, errJobNotSucceeded):
		return exitFail
	case errors.As(err, &ue):
		fmt.Fprintf(env.Stderr, "uli %s: %s\nusage: see `uli help`\n", cmd, ue.msg)
		return exitUsage
	default:
		fmt.Fprintln(env.Stderr, "uli:", err)
		return exitFail
	}
}

// errJobNotSucceeded ends watch with status 1 after the job's block has been printed.
var errJobNotSucceeded = errors.New("job did not succeed")

// parseFlags parses flags that may follow or sit between positional arguments.
func parseFlags(fs *flag.FlagSet, args []string) ([]string, error) {
	fs.SetOutput(io.Discard)
	var pos []string
	for {
		if err := fs.Parse(args); err != nil {
			return nil, usageError{err.Error()}
		}
		if fs.NArg() == 0 {
			return pos, nil
		}
		pos = append(pos, fs.Arg(0))
		args = fs.Args()[1:]
	}
}

// client is a hub address with the key every request carries.
type client struct {
	env  Env
	base string
	key  string
}

// newClient reads the hub address and key; a missing key is a usage error raised before any request.
func newClient(env Env, hubFlag string) (*client, error) {
	addr := hubFlag
	if addr == "" {
		addr = env.Getenv("ULI_HUB")
	}
	if addr == "" {
		addr = "http://127.0.0.1:8080"
	}
	key := readKey(env)
	if key == "" {
		return nil, usageError{"no api key: set ULI_API_KEY or create ~/.uli/hub/api-key"}
	}
	return &client{env: env, base: strings.TrimRight(addr, "/"), key: key}, nil
}

// readKey returns ULI_API_KEY, else the contents of ~/.uli/hub/api-key, else "".
func readKey(env Env) string {
	if k := env.Getenv("ULI_API_KEY"); k != "" {
		return k
	}
	home := env.Getenv("HOME")
	if home == "" {
		return ""
	}
	b, err := os.ReadFile(filepath.Join(home, ".uli", "hub", "api-key"))
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// response is a finished hub answer.
type response struct {
	status int
	header http.Header
	body   []byte
}

// do sends one request and returns the answer; a non-2xx status becomes an error carrying the hub's message.
func (c *client) do(method, path string, query url.Values, body []byte) (response, error) {
	u := c.base + path
	if len(query) > 0 {
		u += "?" + query.Encode()
	}
	req, err := http.NewRequest(method, u, bytes.NewReader(body))
	if err != nil {
		return response{}, err
	}
	req.Header.Set("Authorization", "Bearer "+c.key)
	if len(body) > 0 {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.env.HTTP.Do(req)
	if err != nil {
		return response{}, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		return response{}, err
	}
	r := response{resp.StatusCode, resp.Header, b}
	if resp.StatusCode/100 != 2 {
		return r, newHubError(method, path, resp.StatusCode, b)
	}
	return r, nil
}

// hubError is a non-2xx hub answer. Error reads as the CLI has always printed it.
type hubError struct {
	method, path string
	status       int
	Code         string // the envelope's code, empty when the body has none
	Message      string // the envelope's message, else the body's text
}

func newHubError(method, path string, status int, body []byte) *hubError {
	var e struct {
		Error struct{ Code string } `json:"error"`
	}
	_ = json.Unmarshal(body, &e)
	return &hubError{method, path, status, e.Error.Code, errorMessage(body)}
}

func (e *hubError) Error() string {
	return fmt.Sprintf("%s %s: %d %s", e.method, e.path, e.status, e.Message)
}

// getJSON fetches path and decodes the answer into v.
func (c *client) getJSON(path string, v any) error {
	r, err := c.do("GET", path, nil, nil)
	if err != nil {
		return err
	}
	return json.Unmarshal(r.body, v)
}

// errorMessage extracts the message of an OpenAI-shaped error body, or returns the body's text.
func errorMessage(b []byte) string {
	var e struct {
		Error struct{ Message string } `json:"error"`
	}
	if json.Unmarshal(b, &e) == nil && e.Error.Message != "" {
		return e.Error.Message
	}
	return strings.TrimSpace(string(b))
}
