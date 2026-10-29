// Package jobs holds the job record, its states, dataset validation and progress arithmetic.
package jobs

import (
	"errors"
	"time"

	"uli/hub/wire"
)

var errUnimplemented = errors.New("jobs: unimplemented")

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
	Base        string         `json:"base"`
	State       State          `json:"state"`
	CreatedAt   time.Time      `json:"createdAt"`
	StartedAt   *time.Time     `json:"startedAt"`
	EndedAt     *time.Time     `json:"endedAt"`
	Config      wire.JobConfig `json:"config"`
	Dataset     Dataset        `json:"dataset"`
	Totals      Work           `json:"totals"`
	Node        string         `json:"node"`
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

// ValidateName checks a job name against the adapter id rule.
func ValidateName(name string) error { return errUnimplemented }

// ValidateConfig checks epochs >= 1, 0 <= decay <= epochs, rate > 0 and checkpointEvery >= 1.
func ValidateConfig(c wire.JobConfig) error { return errUnimplemented }

// ParseDataset validates a dataset file and describes it; a non-empty BadRow list means it is refused.
func ParseDataset(data []byte) (Dataset, []BadRow) { panic(errUnimplemented) }

// Totals returns the micro-steps and updates of a job over rows with config c.
func Totals(rows int, c wire.JobConfig) (microSteps, updates int) { panic(errUnimplemented) }

// To moves the job to state s at time now, or returns ErrTransition and leaves it unchanged.
func (j *Job) To(s State, now time.Time) error { return errUnimplemented }

// Epoch is the 1-based epoch the job's progress is in.
func (j *Job) Epoch() int { panic(errUnimplemented) }

// Percent is the share of micro-steps done, from 0 to 100.
func (j *Job) Percent() float64 { panic(errUnimplemented) }

// ETA is the time left at the current node process's rate, and false when it has too few updates to say.
func (j *Job) ETA(now time.Time) (time.Duration, bool) { panic(errUnimplemented) }
