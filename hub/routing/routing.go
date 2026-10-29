// Package routing decides which node gets a job and which node serves a request.
package routing

import (
	"errors"
	"time"

	"uli/hub/jobs"
	"uli/hub/wire"
)

var errUnimplemented = errors.New("routing: unimplemented")

// StaleAfter is how old a node's last heartbeat may be for the node to count as live.
const StaleAfter = 10 * time.Second

// ErrNoNode is returned when no live node holds the requested base.
var ErrNoNode = errors.New("routing: no live node for the base")

// Node is a node's last heartbeat and when it arrived.
type Node struct {
	Beat   wire.Heartbeat `json:"beat"`
	SeenAt time.Time      `json:"seenAt"`
}

// Live reports whether the node's last heartbeat is under StaleAfter old.
func Live(n Node, now time.Time) bool { panic(errUnimplemented) }

// NextJob returns the job to send to node n, or nil.
func NextJob(n Node, all []*jobs.Job) *jobs.Job { panic(errUnimplemented) }

// Route picks the live node for a request to base and adapter, and whether it already stores the adapter.
func Route(nodes []Node, base, adapter string, now time.Time) (Node, bool, error) {
	return Node{}, false, errUnimplemented
}
