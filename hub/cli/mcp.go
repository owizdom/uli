package cli

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/signal"
	"sort"
	"strconv"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"uli/hub/jobs"
)

// runMCP serves the agent tools over stdio. Standard output carries only MCP messages; logs go to env.Stderr.
func runMCP(env Env, args []string) error {
	if len(args) != 0 {
		return usageError{"mcp takes no arguments"}
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	err := NewMCPServer(mcpEnv(env)).Run(ctx, &mcp.StdioTransport{})
	if err == nil || errors.Is(err, io.EOF) || errors.Is(err, context.Canceled) {
		return nil
	}
	return err
}

// mcpEnv returns env with Stdout replaced by Stderr, so a tool can never write into the MCP stream.
func mcpEnv(env Env) Env {
	env.Stdout = env.Stderr
	return env
}

// NewMCPServer returns the uli tool server. Each tool call builds its own client from env, so a missing key
// is a tool error and a key added later is picked up.
func NewMCPServer(env Env) *mcp.Server {
	opts := &mcp.ServerOptions{}
	if env.Stderr != nil {
		opts.Logger = slog.New(slog.NewTextHandler(env.Stderr, nil))
	}
	s := mcp.NewServer(&mcp.Implementation{Name: "uli", Version: "0.1.0"}, opts)
	t := &tools{env: env}
	yes, no := true, false

	mcp.AddTool(s, &mcp.Tool{
		Name:        "uli_check_dataset",
		Description: "Check a local training dataset file (OpenAI chat JSONL) and report its rows, labels, bad rows (first 10 with line and reason), size and sha256. Local only: contacts no hub and needs no key.",
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true},
	}, t.checkDataset)
	mcp.AddTool(s, &mcp.Tool{
		Name:        "uli_submit_job",
		Description: "Validate a dataset file and upload it as a training job for a base model. Refuses a dataset with bad rows without contacting the hub. Returns the job id and, if a node took it within 10 seconds, the node.",
		Annotations: &mcp.ToolAnnotations{DestructiveHint: &no},
	}, t.submitJob)
	mcp.AddTool(s, &mcp.Tool{
		Name:        "uli_job_status",
		Description: "Read one job by id or name: state, updates of total, percent, epoch, elapsed and eta seconds, last 5 losses, eval results, the adapter model name when succeeded and the error when failed.",
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true},
	}, t.jobStatus)
	mcp.AddTool(s, &mcp.Tool{
		Name:        "uli_list_jobs",
		Description: "List every job the hub holds, newest first, with name, id, state and percent.",
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true},
	}, t.listJobs)
	mcp.AddTool(s, &mcp.Tool{
		Name:        "uli_cancel_job",
		Description: "Cancel a job by id or name. The hub has one key, so this stops the job for everyone, including jobs another caller started.",
		Annotations: &mcp.ToolAnnotations{DestructiveHint: &yes},
	}, t.cancelJob)
	mcp.AddTool(s, &mcp.Tool{
		Name:        "uli_eval",
		Description: "Grade a model on every n-th row of a chat dataset file by exact match on the first line of its answer. One request per graded row; sends progress notifications when the client asks for them. With record, stores the result on that job.",
		Annotations: &mcp.ToolAnnotations{DestructiveHint: &no},
	}, t.eval)
	mcp.AddTool(s, &mcp.Tool{
		Name:        "uli_chat",
		Description: "Send one message to a model, given as BASE or BASE:ADAPTER, and return its answer, the serving node and the seconds taken. Thinking is off, as in training.",
		Annotations: &mcp.ToolAnnotations{DestructiveHint: &no},
	}, t.chat)
	mcp.AddTool(s, &mcp.Tool{
		Name:        "uli_list_nodes",
		Description: "List the nodes the hub knows: node id, base model, whether it is live, queue depth and the job it is running.",
		Annotations: &mcp.ToolAnnotations{ReadOnlyHint: true},
	}, t.listNodes)
	return s
}

type tools struct{ env Env }

// client builds the hub client; a missing key comes back as the usage error naming both key sources.
func (t *tools) client() (*client, error) { return newClient(t.env, "") }

// toolError turns a failure into the text of an isError result. A hub error keeps its code and message.
func toolError(err error) error {
	var he *hubError
	if errors.As(err, &he) {
		code := he.Code
		if code == "" {
			code = "http_" + strconv.Itoa(he.status)
		}
		return fmt.Errorf("hub error %s: %s (%s %s returned %d)", code, he.Message, he.method, he.path, he.status)
	}
	var bre *badRowsError
	if errors.As(err, &bre) {
		var sb strings.Builder
		sb.WriteString(bre.Error())
		for _, b := range bre.bad[:min(len(bre.bad), 10)] {
			fmt.Fprintf(&sb, "\nline %d: %s", b.Line, b.Reason)
		}
		return errors.New(sb.String())
	}
	return err
}

type pathIn struct {
	Path string `json:"path" jsonschema:"absolute path of the dataset file on this machine"`
}

type badRowOut struct {
	Line   int    `json:"line"`
	Reason string `json:"reason"`
}

type checkOut struct {
	Rows        int         `json:"rows"`
	Labels      int         `json:"labels"`
	BadRowCount int         `json:"bad_row_count"`
	BadRows     []badRowOut `json:"bad_rows"`
	Bytes       int64       `json:"bytes"`
	SHA256      string      `json:"sha256"`
}

func (t *tools) checkDataset(_ context.Context, _ *mcp.CallToolRequest, in pathIn) (*mcp.CallToolResult, checkOut, error) {
	data, err := os.ReadFile(in.Path)
	if err != nil {
		return nil, checkOut{}, err
	}
	d, bad := jobs.ParseDataset(data)
	out := checkOut{Rows: d.Rows, Labels: d.Labels, BadRowCount: len(bad), BadRows: []badRowOut{}, Bytes: d.Bytes, SHA256: d.SHA256}
	for _, b := range bad[:min(len(bad), 10)] {
		out.BadRows = append(out.BadRows, badRowOut{b.Line, b.Reason})
	}
	return nil, out, nil
}

type submitIn struct {
	Path         string   `json:"path" jsonschema:"absolute path of the dataset file"`
	Base         string   `json:"base" jsonschema:"base model id, for example qwen3.5-9b"`
	Name         string   `json:"name" jsonschema:"job and adapter name: lowercase letters, digits, dot, dash, underscore; at most 64 characters"`
	Epochs       *int     `json:"epochs,omitempty" jsonschema:"training epochs (hub default 3)"`
	LearningRate *float64 `json:"learning_rate,omitempty" jsonschema:"learning rate (hub default 0.0001)"`
	Seed         *int     `json:"seed,omitempty" jsonschema:"random seed (hub default 0)"`
}

type submitOut struct {
	JobID string `json:"job_id"`
	Name  string `json:"name"`
	State string `json:"state"`
	Node  string `json:"node,omitempty"`
}

func (t *tools) submitJob(_ context.Context, _ *mcp.CallToolRequest, in submitIn) (*mcp.CallToolResult, submitOut, error) {
	c, err := t.client()
	if err != nil {
		return nil, submitOut{}, err
	}
	params := map[string]string{}
	if in.Epochs != nil {
		params["epochs"] = strconv.Itoa(*in.Epochs)
	}
	if in.LearningRate != nil {
		params["learning_rate"] = strconv.FormatFloat(*in.LearningRate, 'g', -1, 64)
	}
	if in.Seed != nil {
		params["seed"] = strconv.Itoa(*in.Seed)
	}
	res, err := submitDataset(c, in.Path, in.Base, in.Name, params, submitHooks{})
	if err != nil {
		return nil, submitOut{}, toolError(err)
	}
	return nil, submitOut{JobID: res.Job.ID, Name: res.Job.Name, State: string(res.Job.State), Node: res.Job.Node}, nil
}

type refIn struct {
	Ref string `json:"ref" jsonschema:"job id (j- and 8 hex digits) or job name"`
}

type lossesPair struct {
	Correct int `json:"correct"`
	Total   int `json:"total"`
}

type evalPair struct {
	Adapter *lossesPair `json:"adapter,omitempty"`
	Base    *lossesPair `json:"base,omitempty"`
}

type statusOut struct {
	ID             string    `json:"id"`
	Name           string    `json:"name"`
	State          string    `json:"state"`
	Updates        int       `json:"updates"`
	TotalUpdates   int       `json:"total_updates"`
	Percent        float64   `json:"percent"`
	Epoch          int       `json:"epoch"`
	ElapsedSeconds float64   `json:"elapsed_seconds"`
	ETASeconds     *float64  `json:"eta_seconds,omitempty"`
	LastLosses     []float64 `json:"last_losses"`
	Eval           *evalPair `json:"eval,omitempty"`
	AdapterModel   string    `json:"adapter_model,omitempty"`
	Error          string    `json:"error,omitempty"`
}

func (t *tools) jobStatus(_ context.Context, _ *mcp.CallToolRequest, in refIn) (*mcp.CallToolResult, statusOut, error) {
	c, err := t.client()
	if err != nil {
		return nil, statusOut{}, err
	}
	j, err := fetchJob(c, in.Ref)
	if err != nil {
		return nil, statusOut{}, toolError(err)
	}
	out := statusOut{
		ID: j.ID, Name: j.Name, State: string(j.State),
		Updates: j.Progress.Updates, TotalUpdates: j.Totals.Updates,
		Percent: j.Progress.Percent, Epoch: j.Progress.Epoch,
		ElapsedSeconds: j.Progress.ElapsedSeconds, ETASeconds: j.Progress.ETASeconds,
		LastLosses: append([]float64{}, j.Losses[max(0, len(j.Losses)-5):]...),
		Error:      j.Error,
	}
	if j.Eval.Adapter != nil || j.Eval.Base != nil {
		out.Eval = &evalPair{}
		if r := j.Eval.Adapter; r != nil {
			out.Eval.Adapter = &lossesPair{r.Correct, r.Total}
		}
		if r := j.Eval.Base; r != nil {
			out.Eval.Base = &lossesPair{r.Correct, r.Total}
		}
	}
	if j.State == jobs.Succeeded && j.Adapter != nil {
		out.AdapterModel = j.Adapter.Model
	}
	return nil, out, nil
}

type noIn struct{}

type jobRow struct {
	Name    string  `json:"name"`
	ID      string  `json:"id"`
	State   string  `json:"state"`
	Percent float64 `json:"percent"`
}

type listJobsOut struct {
	Jobs []jobRow `json:"jobs"`
}

func (t *tools) listJobs(_ context.Context, _ *mcp.CallToolRequest, _ noIn) (*mcp.CallToolResult, listJobsOut, error) {
	c, err := t.client()
	if err != nil {
		return nil, listJobsOut{}, err
	}
	js, err := listJobs(c)
	if err != nil {
		return nil, listJobsOut{}, toolError(err)
	}
	sort.SliceStable(js, func(a, b int) bool { return js[a].CreatedAt.After(js[b].CreatedAt) })
	out := listJobsOut{Jobs: []jobRow{}}
	for _, j := range js {
		out.Jobs = append(out.Jobs, jobRow{j.Name, j.ID, string(j.State), j.Progress.Percent})
	}
	return nil, out, nil
}

type cancelOut struct {
	ID    string `json:"id"`
	Name  string `json:"name"`
	State string `json:"state"`
}

func (t *tools) cancelJob(_ context.Context, _ *mcp.CallToolRequest, in refIn) (*mcp.CallToolResult, cancelOut, error) {
	c, err := t.client()
	if err != nil {
		return nil, cancelOut{}, err
	}
	j, err := cancelJob(c, in.Ref)
	if err != nil {
		return nil, cancelOut{}, toolError(err)
	}
	return nil, cancelOut{j.ID, j.Name, string(j.State)}, nil
}

type evalIn struct {
	Model  string `json:"model" jsonschema:"BASE or BASE:ADAPTER"`
	Path   string `json:"path" jsonschema:"absolute path of a chat JSONL file of held-out rows"`
	Every  *int   `json:"every,omitempty" jsonschema:"grade every n-th row (default 5)"`
	Record string `json:"record,omitempty" jsonschema:"job id or name to store the result on"`
	System string `json:"system,omitempty" jsonschema:"system text sent before each row, for example the label list when grading a base model"`
}

type evalOut struct {
	Correct     int     `json:"correct"`
	Total       int     `json:"total"`
	Accuracy    float64 `json:"accuracy"`
	AnswersPath string  `json:"answers_path"`
}

func (t *tools) eval(ctx context.Context, req *mcp.CallToolRequest, in evalIn) (*mcp.CallToolResult, evalOut, error) {
	c, err := t.client()
	if err != nil {
		return nil, evalOut{}, err
	}
	every := 5
	if in.Every != nil {
		every = *in.Every
	}
	if every < 1 {
		return nil, evalOut{}, errors.New("every must be at least 1")
	}
	data, err := os.ReadFile(in.Path)
	if err != nil {
		return nil, evalOut{}, err
	}
	var progress func(done, total int)
	if tok := req.Params.GetProgressToken(); tok != nil && req.Session != nil {
		progress = func(done, total int) {
			_ = req.Session.NotifyProgress(ctx, &mcp.ProgressNotificationParams{
				ProgressToken: tok, Progress: float64(done), Total: float64(total),
				Message: fmt.Sprintf("graded %d of %d rows", done, total),
			})
		}
	}
	var system []chatMessage
	if in.System != "" {
		system = []chatMessage{{"system", in.System}}
	}
	run, err := gradeRows(c, in.Model, system, in.Path, data, every, progress)
	if err != nil {
		return nil, evalOut{}, toolError(err)
	}
	f, err := os.CreateTemp("", "uli-eval-answers-*.jsonl")
	if err != nil {
		return nil, evalOut{}, err
	}
	_, werr := f.Write(run.Answers)
	if cerr := f.Close(); werr == nil {
		werr = cerr
	}
	if werr != nil {
		return nil, evalOut{}, werr
	}
	if run.Failed > 0 && run.HubErr != nil {
		return nil, evalOut{}, fmt.Errorf("%w; %d of %d requests failed and count as wrong; the result was not recorded; answers are in %s", toolError(run.HubErr), run.Failed, run.Total, f.Name())
	}
	if run.Failed > 0 {
		return nil, evalOut{}, fmt.Errorf("%d of %d requests failed and count as wrong; the result was not recorded; answers are in %s", run.Failed, run.Total, f.Name())
	}
	if in.Record != "" {
		if err := recordEval(c, in.Record, in.Model, run.Correct, run.Total); err != nil {
			return nil, evalOut{}, toolError(err)
		}
	}
	return nil, evalOut{run.Correct, run.Total, float64(run.Correct) / float64(run.Total), f.Name()}, nil
}

type chatIn struct {
	Model   string `json:"model" jsonschema:"BASE or BASE:ADAPTER"`
	Message string `json:"message" jsonschema:"the user message"`
	System  string `json:"system,omitempty" jsonschema:"optional system message, sent first"`
}

type chatOut struct {
	Answer  string  `json:"answer"`
	Node    string  `json:"node"`
	Seconds float64 `json:"seconds"`
}

func (t *tools) chat(_ context.Context, _ *mcp.CallToolRequest, in chatIn) (*mcp.CallToolResult, chatOut, error) {
	c, err := t.client()
	if err != nil {
		return nil, chatOut{}, err
	}
	var msgs []chatMessage
	if in.System != "" {
		msgs = append(msgs, chatMessage{"system", in.System})
	}
	msgs = append(msgs, chatMessage{"user", in.Message})
	r, err := chatTurn(c, in.Model, msgs)
	if err != nil {
		return nil, chatOut{}, toolError(err)
	}
	return nil, chatOut{r.Answer, r.Header.Get("Uli-Node"), r.Seconds}, nil
}

type nodeRow struct {
	Node       string `json:"node"`
	Base       string `json:"base"`
	Live       bool   `json:"live"`
	QueueDepth int    `json:"queue_depth"`
	CurrentJob string `json:"current_job,omitempty"`
}

type listNodesOut struct {
	Nodes []nodeRow `json:"nodes"`
}

func (t *tools) listNodes(_ context.Context, _ *mcp.CallToolRequest, _ noIn) (*mcp.CallToolResult, listNodesOut, error) {
	c, err := t.client()
	if err != nil {
		return nil, listNodesOut{}, err
	}
	ns, err := listNodes(c)
	if err != nil {
		return nil, listNodesOut{}, toolError(err)
	}
	out := listNodesOut{Nodes: []nodeRow{}}
	for _, n := range ns {
		r := nodeRow{Node: n.Beat.Node, Base: n.Beat.Base, Live: n.Live, QueueDepth: n.Beat.QueueDepth}
		if n.Beat.Job != nil {
			r.CurrentJob = n.Beat.Job.ID
		}
		out.Nodes = append(out.Nodes, r)
	}
	return nil, out, nil
}
