package routing_test

import (
	"fmt"
	"testing"
	"time"

	"uli/hub/jobs"
	"uli/hub/routing"
	"uli/hub/wire"
)

var t0 = time.Date(2026, 10, 30, 12, 0, 0, 0, time.UTC)

func guard(t *testing.T, fn func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("panicked: %v", r)
		}
	}()
	fn()
}

func node(id, base string, depth int, stored []string, seen time.Time) routing.Node {
	return routing.Node{
		Beat: wire.Heartbeat{
			Node: id, Instance: id + "-inst", URL: "http://" + id, Base: base,
			Adapters:   wire.Adapters{Stored: stored, MaxResident: 5},
			QueueDepth: depth,
		},
		SeenAt: seen,
	}
}

func job(id, base string, state jobs.State, age time.Duration) *jobs.Job {
	return &jobs.Job{ID: id, Name: id, Base: base, State: state, CreatedAt: t0.Add(-age)}
}

func TestHR3(t *testing.T) {
	guard(t, func() {
		n := node("n1", "qwen", 0, nil, t0)
		got := routing.NextJob(n, []*jobs.Job{job("j-1", "qwen", jobs.Queued, time.Minute)})
		if got == nil || got.ID != "j-1" {
			t.Fatalf("NextJob = %v, want j-1", got)
		}
	})
}

func TestHR4(t *testing.T) {
	guard(t, func() {
		n := node("n1", "gemma", 0, nil, t0)
		got := routing.NextJob(n, []*jobs.Job{job("j-1", "qwen", jobs.Queued, time.Minute)})
		if got != nil {
			t.Fatalf("NextJob = %v, want nil", got.ID)
		}
	})
}

func TestHR5(t *testing.T) {
	guard(t, func() {
		n := node("n1", "qwen", 0, nil, t0)
		newer := job("j-new", "qwen", jobs.Queued, time.Minute)
		older := job("j-old", "qwen", jobs.Queued, time.Hour)
		for _, all := range [][]*jobs.Job{{older, newer}, {newer, older}} {
			got := routing.NextJob(n, all)
			if got == nil || got.ID != "j-old" {
				t.Fatalf("NextJob = %v, want j-old", got)
			}
		}
	})
}

func TestHR6(t *testing.T) {
	guard(t, func() {
		first := job("j-1", "qwen", jobs.Training, time.Hour)
		first.Node = "n1"
		first.Instance = "n1-inst"
		second := job("j-2", "qwen", jobs.Queued, time.Minute)
		all := []*jobs.Job{first, second}

		busy := node("n1", "qwen", 0, nil, t0)
		busy.Beat.Job = &wire.NodeJob{ID: "j-1", Phase: "training"}
		if got := routing.NextJob(busy, all); got != nil {
			t.Fatalf("node reporting a job got %v, want nil", got.ID)
		}

		silent := node("n1", "qwen", 0, nil, t0)
		got := routing.NextJob(silent, all)
		if got == nil || got.ID != "j-1" {
			t.Fatalf("node holding a training job got %v, want j-1 again", got)
		}
	})
}

func TestHR11(t *testing.T) {
	guard(t, func() {
		nodes := []routing.Node{node("g", "gemma", 0, nil, t0), node("q", "qwen", 0, nil, t0)}
		for i := 0; i < 5; i++ {
			got, _, err := routing.Route(nodes, "qwen", "", t0.Add(time.Second))
			if err != nil || got.Beat.Node != "q" {
				t.Fatalf("Route = %v, %v, want node q", got.Beat.Node, err)
			}
		}
	})
}

func TestHR12(t *testing.T) {
	guard(t, func() {
		_, _, err := routing.Route([]routing.Node{node("g", "gemma", 0, nil, t0)}, "qwen", "", t0)
		if err != routing.ErrNoNode {
			t.Fatalf("only gemma live: err = %v, want ErrNoNode", err)
		}
		q := node("q", "qwen", 0, nil, t0)
		if !routing.Live(q, t0.Add(9*time.Second)) {
			t.Fatalf("node 9s old reported not live")
		}
		if routing.Live(q, t0.Add(11*time.Second)) {
			t.Fatalf("node 11s old reported live")
		}
		_, _, err = routing.Route([]routing.Node{q}, "qwen", "", t0.Add(11*time.Second))
		if err != routing.ErrNoNode {
			t.Fatalf("silent qwen node: err = %v, want ErrNoNode", err)
		}
	})
}

func TestHR13(t *testing.T) {
	guard(t, func() {
		a := node("a", "qwen", 3, []string{"x"}, t0)
		b := node("b", "qwen", 0, nil, t0)
		got, cached, err := routing.Route([]routing.Node{b, a}, "qwen", "x", t0)
		if err != nil || got.Beat.Node != "a" || !cached {
			t.Fatalf("Route = %v, cached %v, err %v, want a, true", got.Beat.Node, cached, err)
		}
	})
}

func TestHR14(t *testing.T) {
	guard(t, func() {
		a := node("a", "qwen", 3, []string{"x"}, t0)
		b := node("b", "qwen", 0, nil, t0.Add(10*time.Second))
		got, cached, err := routing.Route([]routing.Node{a, b}, "qwen", "x", t0.Add(11*time.Second))
		if err != nil || got.Beat.Node != "b" || cached {
			t.Fatalf("Route = %v, cached %v, err %v, want b, false", got.Beat.Node, cached, err)
		}
	})
}

func TestHR15(t *testing.T) {
	guard(t, func() {
		a := node("a", "qwen", 2, nil, t0)
		b := node("b", "qwen", 0, nil, t0)
		got, cached, err := routing.Route([]routing.Node{a, b}, "qwen", "", t0)
		if err != nil || got.Beat.Node != "b" || cached {
			t.Fatalf("Route = %v, cached %v, err %v, want b, false", got.Beat.Node, cached, err)
		}
	})
}

func TestHR16(t *testing.T) {
	guard(t, func() {
		a := node("a", "qwen", 1, nil, t0)
		b := node("b", "qwen", 1, nil, t0)
		counts := map[string]int{}
		for i := 0; i < 10; i++ {
			order := []routing.Node{a, b}
			if i%2 == 1 {
				order = []routing.Node{b, a}
			}
			got, _, err := routing.Route(order, "qwen", "", t0)
			if err != nil {
				t.Fatalf("Route: %v", err)
			}
			counts[got.Beat.Node]++
		}
		if counts["a"] != 10 || counts["b"] != 0 {
			t.Fatalf("picks = %s, want a 10 and b 0", fmt.Sprint(counts))
		}
	})
}
