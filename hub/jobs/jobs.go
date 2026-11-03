// Package jobs holds the job record, its states, dataset validation and progress arithmetic.
package jobs

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"time"

	"uli/hub/wire"
)

// State is a job's place in its life: "queued", "training", "succeeded", "failed" or "cancelled".
type State string

// The five job states.
const (
	Queued    State = "queued"
	Training  State = "training"
	Succeeded State = "succeeded"
	Failed    State = "failed"
	Cancelled State = "cancelled"
)

// ErrTransition is returned for a state move the job record does not allow.
var ErrTransition = errors.New("jobs: transition not allowed")

// Dataset describes a validated dataset file.
type Dataset struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
	Rows   int    `json:"rows"`
	Labels int    `json:"labels"`
	System string `json:"system"`
}

// BadRow names a dataset line that breaks a rule.
type BadRow struct {
	Line   int    `json:"line"`
	Reason string `json:"reason"`
}

// Work is the amount of training a job holds: micro-steps and optimizer updates.
type Work struct {
	MicroSteps int `json:"microSteps"`
	Updates    int `json:"updates"`
}

// Anchor is the time and update count when a job was last sent to a node process; ETA counts from it.
type Anchor struct {
	At      time.Time `json:"at"`
	Updates int       `json:"updates"`
}

// Progress is what the node reported, plus the figures computed at read time.
type Progress struct {
	MicroSteps     int      `json:"microSteps"`
	Tokens         int64    `json:"tokens"`
	Updates        int      `json:"updates"`
	Epoch          int      `json:"epoch"`
	Percent        float64  `json:"percent"`
	ElapsedSeconds float64  `json:"elapsedSeconds"`
	ETASeconds     *float64 `json:"etaSeconds"`
}

// Checkpoint describes the latest checkpoint the hub holds.
type Checkpoint struct {
	Updates      int       `json:"updates"`
	MicroSteps   int       `json:"microSteps"`
	SHA256       string    `json:"sha256"`
	Bytes        int64     `json:"bytes"`
	At           time.Time `json:"at"`
	WriteSeconds float64   `json:"writeSeconds"`
}

// Resume records one restart of the training node.
type Resume struct {
	At          time.Time `json:"at"`
	FromUpdates int       `json:"fromUpdates"`
}

// AdapterInfo names the adapter a succeeded job produced.
type AdapterInfo struct {
	ID     string `json:"id"`
	Model  string `json:"model"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

// EvalResult is one graded run recorded by the CLI.
type EvalResult struct {
	Correct int       `json:"correct"`
	Total   int       `json:"total"`
	At      time.Time `json:"at"`
}

// Eval holds the graded runs of the job's adapter and of the base.
type Eval struct {
	Adapter *EvalResult `json:"adapter"`
	Base    *EvalResult `json:"base"`
}

// Job is the hub's record of one training job.
type Job struct {
	ID          string         `json:"id"`
	Name        string         `json:"name"`
	Owner       string         `json:"owner,omitempty"`
	Base        string         `json:"base"`
	State       State          `json:"state"`
	CreatedAt   time.Time      `json:"createdAt"`
	StartedAt   *time.Time     `json:"startedAt"`
	EndedAt     *time.Time     `json:"endedAt"`
	Config      wire.JobConfig `json:"config"`
	Dataset     Dataset        `json:"dataset"`
	Totals      Work           `json:"totals"`
	Node        string         `json:"node"`
	NodeKind    string         `json:"nodeKind,omitempty"`
	Instance    string         `json:"instance"`
	Anchor      *Anchor        `json:"anchor"`
	Progress    Progress       `json:"progress"`
	Losses      []float64      `json:"losses"`
	Checkpoint  *Checkpoint    `json:"checkpoint"`
	Resumes     []Resume       `json:"resumes"`
	Adapter     *AdapterInfo   `json:"adapter"`
	Eval        Eval           `json:"eval"`
	Error       string         `json:"error"`
	DataDeleted bool           `json:"dataDeleted"`
}

// DefaultConfig returns the defaults: 3 epochs, decay 1, rate 1e-4, seed 0, rank 8, scale 10,
// accumulation 4, 256 tokens, a checkpoint every 25 updates.
func DefaultConfig() wire.JobConfig {
	return wire.JobConfig{
		Epochs: 3, DecayEpochs: 1, LearningRate: 1e-4, Seed: 0,
		Rank: 8, Scale: 10, Accumulation: 4, MaxTokens: 256, CheckpointEvery: 25,
	}
}

var nameRule = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,63}$`)

// minETAUpdates is how many updates a node process must finish before ETA gives a figure.
const minETAUpdates = 5

// ValidateName checks a job name against the adapter id rule.
func ValidateName(name string) error {
	if !nameRule.MatchString(name) {
		return fmt.Errorf("name %q must match %s", name, nameRule)
	}
	return nil
}

// ValidateConfig checks epochs >= 1, 0 <= decay <= epochs, rate > 0 and checkpointEvery >= 1.
func ValidateConfig(c wire.JobConfig) error {
	switch {
	case c.Epochs < 1:
		return errors.New("epochs must be at least 1")
	case c.DecayEpochs < 0 || c.DecayEpochs > c.Epochs:
		return errors.New("decay_epochs must be between 0 and epochs")
	case !(c.LearningRate > 0):
		return errors.New("learning_rate must be above 0")
	case c.CheckpointEvery < 1:
		return errors.New("checkpoint_every must be at least 1")
	}
	return nil
}

// ParseDataset validates a dataset file and describes it; a non-empty BadRow list means it is refused.
func ParseDataset(data []byte) (Dataset, []BadRow) {
	sum := sha256.Sum256(data)
	d := Dataset{SHA256: hex.EncodeToString(sum[:]), Bytes: int64(len(data))}
	var bad []BadRow
	labels := map[string]bool{}
	systems := map[string]bool{}
	lines := bytes.Split(data, []byte("\n"))
	for i, line := range lines {
		if i == len(lines)-1 && len(line) == 0 {
			break
		}
		system, label, reason := checkRow(line)
		if reason != "" {
			bad = append(bad, BadRow{Line: i + 1, Reason: reason})
			continue
		}
		d.Rows++
		labels[label] = true
		systems[system] = true
	}
	d.Labels = len(labels)
	if len(systems) == 1 {
		for s := range systems {
			d.System = s
		}
	}
	if d.Rows == 0 && len(bad) == 0 {
		bad = append(bad, BadRow{Line: 1, Reason: "the dataset has no rows"})
	}
	return d, bad
}

type rowMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

// exactKeys decodes a JSON object whose keys are exactly want, matched case-sensitively.
func exactKeys(raw []byte, want ...string) (map[string]json.RawMessage, error) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, err
	}
	if m == nil || len(m) != len(want) {
		return nil, fmt.Errorf("want exactly the keys %v", want)
	}
	for _, k := range want {
		if _, ok := m[k]; !ok {
			return nil, fmt.Errorf("want exactly the keys %v", want)
		}
	}
	return m, nil
}

// decodeMessages returns the messages of a row that has exactly the key messages, each with exactly role and content.
func decodeMessages(line []byte) ([]rowMessage, string) {
	top, err := exactKeys(line, "messages")
	if err != nil {
		return nil, "not a JSON object of the expected shape: " + err.Error()
	}
	var raws []json.RawMessage
	if err := json.Unmarshal(top["messages"], &raws); err != nil {
		return nil, "not a JSON object of the expected shape: " + err.Error()
	}
	msgs := make([]rowMessage, len(raws))
	for i, r := range raws {
		if _, err := exactKeys(r, "role", "content"); err != nil {
			return nil, "not a JSON object of the expected shape: " + err.Error()
		}
		if err := json.Unmarshal(r, &msgs[i]); err != nil {
			return nil, "not a JSON object of the expected shape: " + err.Error()
		}
	}
	return msgs, ""
}

// checkRow validates one dataset line and returns its system and assistant content, or the broken rule.
func checkRow(line []byte) (system, label, reason string) {
	msgs, reason := decodeMessages(line)
	if reason != "" {
		return "", "", reason
	}
	if len(msgs) < 2 || len(msgs) > 3 {
		return "", "", "messages must be an optional system message, one user message and one assistant message"
	}
	roles := []string{"user", "assistant"}
	if len(msgs) == 3 {
		roles = []string{"system", "user", "assistant"}
	}
	text := make([]string, len(msgs))
	for i, m := range msgs {
		if m.Role != roles[i] {
			return "", "", fmt.Sprintf("message %d has role %q, want %q", i+1, m.Role, roles[i])
		}
		s, ok := m.Content.(string)
		if !ok {
			return "", "", fmt.Sprintf("message %d content must be a string", i+1)
		}
		if m.Role != "system" && s == "" {
			return "", "", fmt.Sprintf("message %d content is empty", i+1)
		}
		text[i] = s
	}
	if len(msgs) == 3 {
		system = text[0]
	}
	return system, text[len(text)-1], ""
}

// Totals returns the micro-steps and updates of a job over rows with config c.
func Totals(rows int, c wire.JobConfig) (microSteps, updates int) {
	microSteps = rows * c.Epochs
	if c.Accumulation > 0 {
		updates = (microSteps + c.Accumulation - 1) / c.Accumulation
	}
	return microSteps, updates
}

// To moves the job to state s at time now, or returns ErrTransition and leaves it unchanged.
func (j *Job) To(s State, now time.Time) error {
	switch {
	case j.State == Queued && s == Training:
		if j.StartedAt == nil {
			t := now
			j.StartedAt = &t
		}
	case j.State == Queued && s == Cancelled,
		j.State == Training && (s == Succeeded || s == Failed || s == Cancelled):
		t := now
		j.EndedAt = &t
	default:
		return fmt.Errorf("%w: %s to %s", ErrTransition, j.State, s)
	}
	j.State = s
	return nil
}

// Epoch is the 1-based epoch the job's progress is in.
func (j *Job) Epoch() int {
	if j.Dataset.Rows <= 0 {
		return 1
	}
	e := j.Progress.MicroSteps/j.Dataset.Rows + 1
	if j.Config.Epochs > 0 && e > j.Config.Epochs {
		e = j.Config.Epochs
	}
	return e
}

// Percent is the share of micro-steps done, from 0 to 100.
func (j *Job) Percent() float64 {
	if j.Totals.MicroSteps <= 0 {
		return 0
	}
	p := float64(j.Progress.MicroSteps) * 100 / float64(j.Totals.MicroSteps)
	return min(p, 100)
}

// ETA is the time left at the current node process's rate, and false when it has too few updates to say.
func (j *Job) ETA(now time.Time) (time.Duration, bool) {
	if j.Anchor == nil {
		return 0, false
	}
	done := j.Progress.Updates - j.Anchor.Updates
	if done < minETAUpdates {
		return 0, false
	}
	left := max(j.Totals.Updates-j.Progress.Updates, 0)
	perUpdate := float64(now.Sub(j.Anchor.At)) / float64(done)
	return time.Duration(perUpdate * float64(left)), true
}
