// Package routing decides which node gets a job and which node serves a request.
package routing

import (
	"errors"
	"slices"
	"time"

	"uli/hub/jobs"
	"uli/hub/wire"
)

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
func Live(n Node, now time.Time) bool { return now.Sub(n.SeenAt) < StaleAfter }

// NextJob returns the job to send to node n, or nil. A node that reports a job gets nothing.
// A node the hub holds a training job on gets that job again. Otherwise it gets the oldest
// queued job for its base.
func NextJob(n Node, all []*jobs.Job) *jobs.Job {
	if n.Beat.Job != nil {
		return nil
	}
	var oldest *jobs.Job
	for _, j := range all {
		if j.State == jobs.Training && j.Node == n.Beat.Node {
			return j
		}
		if j.State == jobs.Queued && j.Base == n.Beat.Base &&
			(oldest == nil || j.CreatedAt.Before(oldest.CreatedAt)) {
			oldest = j
		}
	}
	return oldest
}

// Route picks the live node for a request to base and adapter, and whether it already stores the adapter.
// Nodes order by adapter stored, then lower queue depth, then lower node id.
func Route(nodes []Node, base, adapter string, now time.Time) (Node, bool, error) {
	var best Node
	var bestCached, found bool
	for _, n := range nodes {
		if n.Beat.Base != base || !Live(n, now) {
			continue
		}
		cached := adapter != "" && slices.Contains(n.Beat.Adapters.Stored, adapter)
		if found && !better(n, cached, best, bestCached) {
			continue
		}
		best, bestCached, found = n, cached, true
	}
	if !found {
		return Node{}, false, ErrNoNode
	}
	return best, bestCached, nil
}

func better(a Node, aCached bool, b Node, bCached bool) bool {
	if aCached != bCached {
		return aCached
	}
	if a.Beat.QueueDepth != b.Beat.QueueDepth {
		return a.Beat.QueueDepth < b.Beat.QueueDepth
	}
	return a.Beat.Node < b.Beat.Node
}
