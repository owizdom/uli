// Package wire holds the JSON shapes the hub and the nodes exchange.
package wire

// BaseIdentity names the base model a node holds.
type BaseIdentity struct {
	Artifact   string `json:"artifact"`
	Revision   string `json:"revision"`
	WeightHash string `json:"weightHash"`
}

// Adapters lists the adapters a node stores and holds in memory.
type Adapters struct {
	Stored      []string `json:"stored"`
	Resident    []string `json:"resident"`
	MaxResident int      `json:"maxResident"`
}

// Load is a node's load over the last 60 seconds.
type Load struct {
	RequestsPerMinute   float64 `json:"requestsPerMinute"`
	TrainingShare       float64 `json:"trainingShare"`
	LongestPieceSeconds float64 `json:"longestPieceSeconds"`
}

// Losses lists the mean loss of each optimizer update, starting at update From.
type Losses struct {
	From   int       `json:"from"`
	Values []float64 `json:"values"`
}

// NodeJob is a node's report on the job it holds.
type NodeJob struct {
	ID          string `json:"id"`
	Phase       string `json:"phase"`
	MicroSteps  int    `json:"microSteps"`
	Tokens      int64  `json:"tokens"`
	Updates     int    `json:"updates"`
	Losses      Losses `json:"losses"`
	Outcome     string `json:"outcome"`
	Error       string `json:"error"`
	DataDeleted bool   `json:"dataDeleted"`
}

// Heartbeat is the body of a node's heartbeat; it also registers the node.
type Heartbeat struct {
	Node         string       `json:"node"`
	Instance     string       `json:"instance"`
	URL          string       `json:"url"`
	Base         string       `json:"base"`
	BaseIdentity BaseIdentity `json:"baseIdentity"`
	Adapters     Adapters     `json:"adapters"`
	QueueDepth   int          `json:"queueDepth"`
	Load         Load         `json:"load"`
	Job          *NodeJob     `json:"job"`
	// Kind is "uli-node" or "darkbloom-provider"; a heartbeat without it counts as "uli-node".
	Kind string `json:"kind,omitempty"`
}

// JobConfig is the training configuration of a job.
type JobConfig struct {
	Epochs          int     `json:"epochs"`
	DecayEpochs     int     `json:"decayEpochs"`
	LearningRate    float64 `json:"learningRate"`
	Seed            uint64  `json:"seed"`
	Rank            int     `json:"rank"`
	Scale           float64 `json:"scale"`
	Accumulation    int     `json:"accumulation"`
	MaxTokens       int     `json:"maxTokens"`
	CheckpointEvery int     `json:"checkpointEvery"`
}

// DatasetRef identifies a job's dataset file.
type DatasetRef struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
	Rows   int    `json:"rows"`
}

// CheckpointRef identifies a job's latest checkpoint file.
type CheckpointRef struct {
	SHA256     string `json:"sha256"`
	Bytes      int64  `json:"bytes"`
	Updates    int    `json:"updates"`
	MicroSteps int    `json:"microSteps"`
}

// Assignment is a job sent to a node; Checkpoint is nil for a fresh start.
type Assignment struct {
	ID         string         `json:"id"`
	Name       string         `json:"name"`
	Base       string         `json:"base"`
	Config     JobConfig      `json:"config"`
	Dataset    DatasetRef     `json:"dataset"`
	Checkpoint *CheckpointRef `json:"checkpoint"`
}

// HeartbeatReply answers a heartbeat; Assign is nil when nothing is sent.
type HeartbeatReply struct {
	Assign *Assignment `json:"assign"`
	Cancel []string    `json:"cancel"`
}
