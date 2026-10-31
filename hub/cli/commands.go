package cli

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"uli/hub/api"
	"uli/hub/jobs"
	"uli/hub/routing"
	"uli/hub/store"
)

const (
	assignWait    = 10 * time.Second
	assignPoll    = 500 * time.Millisecond
	watchInterval = 2 * time.Second
	evalMaxTokens = 32
)

// nodeView is one entry of the hub's node list.
type nodeView struct {
	routing.Node
	Live bool `json:"live"`
}

// hubFlag adds --hub to fs.
func hubFlag(fs *flag.FlagSet) *string {
	return fs.String("hub", "", "hub URL (default $ULI_HUB or http://127.0.0.1:8080)")
}

// runHub serves the hub's API from a store directory.
func runHub(env Env, args []string) error {
	fs := flag.NewFlagSet("hub", flag.ContinueOnError)
	addr := fs.String("addr", "127.0.0.1:8080", "listen address")
	dir := fs.String("dir", "", "store directory (default ~/.uli/hub)")
	if _, err := parseFlags(fs, args); err != nil {
		return err
	}
	if *dir == "" {
		home := env.Getenv("HOME")
		if home == "" {
			return usageError{"no --dir and no HOME"}
		}
		*dir = filepath.Join(home, ".uli", "hub")
	}
	if err := os.MkdirAll(*dir, 0o700); err != nil {
		return err
	}
	key, err := hubKey(env, *dir)
	if err != nil {
		return err
	}
	st, err := store.Open(*dir)
	if err != nil {
		return err
	}
	srv := &http.Server{Addr: *addr, Handler: api.New(st, key, env.Now, env.HTTP)}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	go func() {
		<-ctx.Done()
		_ = srv.Close()
	}()
	fmt.Fprintf(env.Stdout, "uli hub: serving %s from %s\n", *addr, *dir)
	if err := srv.ListenAndServe(); err != http.ErrServerClosed {
		return err
	}
	return nil
}

// hubKey returns ULI_API_KEY, else the key file in dir, creating the file with 32 random bytes in hex.
func hubKey(env Env, dir string) (string, error) {
	if k := env.Getenv("ULI_API_KEY"); k != "" {
		return k, nil
	}
	path := filepath.Join(dir, "api-key")
	if b, err := os.ReadFile(path); err == nil {
		return strings.TrimSpace(string(b)), nil
	}
	raw := make([]byte, 32)
	if _, err := rand.Read(raw); err != nil {
		return "", err
	}
	key := hex.EncodeToString(raw)
	if err := os.WriteFile(path, []byte(key+"\n"), 0o600); err != nil {
		return "", err
	}
	return key, nil
}

// runSubmit validates a dataset locally, uploads it and reports the assignment.
func runSubmit(env Env, args []string) error {
	fs := flag.NewFlagSet("submit", flag.ContinueOnError)
	hub := hubFlag(fs)
	base := fs.String("base", "", "base model id")
	name := fs.String("name", "", "job and adapter name")
	params := map[string]*string{
		"epochs":           fs.String("epochs", "", "epochs"),
		"decay_epochs":     fs.String("decay-epochs", "", "decay epochs"),
		"learning_rate":    fs.String("learning-rate", "", "learning rate"),
		"seed":             fs.String("seed", "", "seed"),
		"checkpoint_every": fs.String("checkpoint-every", "", "updates between checkpoints"),
	}
	pos, err := parseFlags(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 1 || *base == "" || *name == "" {
		return usageError{"want FILE --base B --name N"}
	}
	c, err := newClient(env, *hub)
	if err != nil {
		return err
	}
	data, err := os.ReadFile(pos[0])
	if err != nil {
		return err
	}
	d, bad := jobs.ParseDataset(data)
	if len(bad) > 0 {
		for _, b := range bad[:min(len(bad), 10)] {
			fmt.Fprintf(env.Stderr, "line %d: %s\n", b.Line, b.Reason)
		}
		return fmt.Errorf("%d bad rows in %s, nothing uploaded", len(bad), pos[0])
	}
	digest := d.SHA256
	fmt.Fprintf(env.Stdout, "dataset %s examples · %d labels · 0 bad rows · %s\n", thousands(d.Rows), d.Labels, byteSize(d.Bytes))

	q := url.Values{"name": {*name}, "base": {*base}}
	for k, v := range params {
		if *v != "" {
			q.Set(k, *v)
		}
	}
	r, err := c.do("POST", "/v1/jobs", q, data)
	if err != nil {
		return err
	}
	var j jobs.Job
	if err := json.Unmarshal(r.body, &j); err != nil {
		return err
	}
	fmt.Fprintf(env.Stdout, "uploaded sha256 %s…%s\n", digest[:4], digest[len(digest)-4:])

	for waited := time.Duration(0); j.State == jobs.Queued && waited < assignWait; waited += assignPoll {
		time.Sleep(assignPoll)
		if err := c.getJSON("/v1/jobs/"+j.ID, &j); err != nil {
			return err
		}
	}
	if j.State == jobs.Queued {
		fmt.Fprintf(env.Stdout, "job %s (%s) queued for a node holding %s\n", j.Name, j.ID, j.Base)
		return nil
	}
	fmt.Fprintf(env.Stdout, "assigned node %s · %s resident · %s\n", j.Node, j.Base, nodeActivity(c, j.Node))
	fmt.Fprintf(env.Stdout, "job %s (%s) queued → %s\n", j.Name, j.ID, j.State)
	return nil
}

// nodeActivity says whether the named node holds a job; unknown nodes read as idle.
func nodeActivity(c *client, node string) string {
	var ns []nodeView
	if c.getJSON("/v1/nodes", &ns) == nil {
		for _, n := range ns {
			if n.Beat.Node == node && n.Beat.Job != nil {
				return "training"
			}
		}
	}
	return "idle"
}

// runWatch shows a job until it ends: it redraws on a terminal and prints each changed block otherwise.
func runWatch(env Env, args []string) error {
	fs := flag.NewFlagSet("watch", flag.ContinueOnError)
	hub := hubFlag(fs)
	pos, err := parseFlags(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return usageError{"want REF"}
	}
	c, err := newClient(env, *hub)
	if err != nil {
		return err
	}
	last, drawn := "", 0
	for {
		var j jobs.Job
		if err := c.getJSON("/v1/jobs/"+url.PathEscape(pos[0]), &j); err != nil {
			return err
		}
		var node *routing.Node
		var ns []nodeView
		if c.getJSON("/v1/nodes", &ns) == nil {
			for i := range ns {
				if ns[i].Beat.Node == j.Node && j.Node != "" {
					node = &ns[i].Node
				}
			}
		}
		out := RenderWatch(j, node, env.Now())
		if out != last {
			if env.TTY {
				if drawn > 0 {
					fmt.Fprintf(env.Stdout, "\x1b[%dA\x1b[J", drawn)
				}
				drawn = strings.Count(out, "\n")
			} else if last != "" {
				fmt.Fprintln(env.Stdout)
			}
			fmt.Fprint(env.Stdout, out)
			last = out
		}
		switch j.State {
		case jobs.Succeeded:
			return nil
		case jobs.Failed, jobs.Cancelled:
			return errJobNotSucceeded
		}
		time.Sleep(watchInterval)
	}
}

// runStatus prints the jobs and nodes tables.
func runStatus(env Env, args []string) error {
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	hub := hubFlag(fs)
	pos, err := parseFlags(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 0 {
		return usageError{"status takes no arguments"}
	}
	c, err := newClient(env, *hub)
	if err != nil {
		return err
	}
	var js []jobs.Job
	var ns []nodeView
	if err := c.getJSON("/v1/jobs", &js); err != nil {
		return err
	}
	if err := c.getJSON("/v1/nodes", &ns); err != nil {
		return err
	}
	nodes := make([]routing.Node, len(ns))
	for i, n := range ns {
		nodes[i] = n.Node
	}
	fmt.Fprint(env.Stdout, RenderStatus(js, nodes, env.Now()))
	return nil
}

// runCancel cancels a job.
func runCancel(env Env, args []string) error {
	fs := flag.NewFlagSet("cancel", flag.ContinueOnError)
	hub := hubFlag(fs)
	pos, err := parseFlags(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return usageError{"want REF"}
	}
	c, err := newClient(env, *hub)
	if err != nil {
		return err
	}
	r, err := c.do("POST", "/v1/jobs/"+url.PathEscape(pos[0])+"/cancel", nil, nil)
	if err != nil {
		return err
	}
	var j jobs.Job
	if err := json.Unmarshal(r.body, &j); err != nil {
		return err
	}
	fmt.Fprintf(env.Stdout, "job %s (%s) %s\n", j.Name, j.ID, j.State)
	return nil
}

// chatMessage is one message of a chat request.
type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ask sends one greedy, non-streaming chat request and returns the first choice's content and the response headers.
func (c *client) ask(model string, msgs []chatMessage, maxTokens int) (string, http.Header, error) {
	// Thinking off, as uli trains; a provider defaults Qwen3.5 to thinking (design 0006 10.13).
	req := map[string]any{"model": model, "messages": msgs, "temperature": 0, "stream": false, "enable_thinking": false}
	if maxTokens > 0 {
		req["max_tokens"] = maxTokens
	}
	body, _ := json.Marshal(req)
	r, err := c.do("POST", "/v1/chat/completions", nil, body)
	if err != nil {
		return "", nil, err
	}
	var out struct {
		Choices []struct {
			Message chatMessage `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(r.body, &out); err != nil || len(out.Choices) == 0 {
		return "", nil, fmt.Errorf("chat answer has no choices")
	}
	return out.Choices[0].Message.Content, r.header, nil
}

// runChat reads lines from stdin and prints the model's answers; "/base TEXT" asks the base model.
func runChat(env Env, args []string) error {
	fs := flag.NewFlagSet("chat", flag.ContinueOnError)
	hub := hubFlag(fs)
	pos, err := parseFlags(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 1 {
		return usageError{"want MODEL"}
	}
	c, err := newClient(env, *hub)
	if err != nil {
		return err
	}
	model, base := pos[0], pos[0]
	if i := strings.IndexByte(base, ':'); i >= 0 {
		base = base[:i]
	}
	connected := false
	sc := bufio.NewScanner(env.Stdin)
	for sc.Scan() {
		text, target := strings.TrimSpace(sc.Text()), model
		if rest, ok := strings.CutPrefix(text, "/base "); ok {
			text, target = strings.TrimSpace(rest), base
		}
		if text == "" {
			continue
		}
		start := time.Now()
		answer, h, err := c.ask(target, []chatMessage{{"user", text}}, 0)
		if err != nil {
			return err
		}
		if !connected {
			cached := "adapter loaded on request"
			if h.Get("Uli-Adapter-Cached") == "true" {
				cached = "adapter cached"
			}
			fmt.Fprintf(env.Stdout, "connected · node %s · %s\n", h.Get("Uli-Node"), cached)
			connected = true
		}
		fmt.Fprintf(env.Stdout, "%s  (%.2f s)\n", answer, time.Since(start).Seconds())
	}
	return sc.Err()
}

// Grade reports whether a model's answer content matches the expected label:
// keep the first line, trim it, and compare exactly.
func Grade(content, expected string) bool {
	first, _, _ := strings.Cut(content, "\n")
	return strings.TrimSpace(first) == expected
}

// evalAnswer is one line of the --answers file; Index is the zero-based row of the dataset.
type evalAnswer struct {
	Index    int    `json:"index"`
	Query    string `json:"query"`
	Expected string `json:"expected"`
	Answer   string `json:"answer"`
	Correct  bool   `json:"correct"`
	Error    string `json:"error,omitempty"`
}

// runEval sends every n-th row of a chat dataset to a model and grades the answers.
func runEval(env Env, args []string) error {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	hub := hubFlag(fs)
	every := fs.Int("every", 5, "grade every n-th row")
	sysFile := fs.String("system-file", "", "file whose text is sent as the system message")
	record := fs.String("record", "", "job to record the result on")
	answers := fs.String("answers", "", "file that receives one JSON line per graded row")
	pos, err := parseFlags(fs, args)
	if err != nil {
		return err
	}
	if len(pos) != 2 || *every < 1 {
		return usageError{"want MODEL FILE and --every of at least 1"}
	}
	c, err := newClient(env, *hub)
	if err != nil {
		return err
	}
	model := pos[0]
	var system []chatMessage
	if *sysFile != "" {
		b, err := os.ReadFile(*sysFile)
		if err != nil {
			return err
		}
		system = []chatMessage{{"system", string(b)}}
	}
	data, err := os.ReadFile(pos[1])
	if err != nil {
		return err
	}
	lines := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	var answerLog bytes.Buffer
	correct, total, failed := 0, 0, 0
	for i := 0; i < len(lines); i += *every {
		var row struct{ Messages []chatMessage }
		if err := json.Unmarshal([]byte(lines[i]), &row); err != nil || len(row.Messages) < 2 {
			return fmt.Errorf("%s line %d is not a chat row", pos[1], i+1)
		}
		user, want := row.Messages[len(row.Messages)-2], row.Messages[len(row.Messages)-1]
		got, _, err := c.ask(model, append(append([]chatMessage(nil), system...), user), evalMaxTokens)
		total++
		ok := err == nil && Grade(got, want.Content)
		if ok {
			correct++
		}
		entry := evalAnswer{Index: i, Query: user.Content, Expected: want.Content, Answer: got, Correct: ok}
		if err != nil {
			failed++
			entry.Error = err.Error()
		}
		line, _ := json.Marshal(entry)
		answerLog.Write(append(line, '\n'))
	}
	if total == 0 {
		return fmt.Errorf("%s has no rows", pos[1])
	}
	if *answers != "" {
		if err := os.WriteFile(*answers, answerLog.Bytes(), 0o600); err != nil {
			return err
		}
	}
	fmt.Fprintf(env.Stdout, "%s: %.1f%% exact match (%d of %d)\n", model, pct(correct, total), correct, total)
	if failed > 0 {
		return fmt.Errorf("%d of %d requests failed and count as wrong; the result was not recorded", failed, total)
	}
	if *record != "" {
		body, _ := json.Marshal(map[string]any{"model": model, "correct": correct, "total": total})
		if _, err := c.do("POST", "/v1/jobs/"+url.PathEscape(*record)+"/eval", nil, body); err != nil {
			return err
		}
	}
	return nil
}
