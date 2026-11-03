package api

import (
	"bytes"
	"encoding/json"
	"io"
	"log"
	"os"
	"path/filepath"
	"sync"
	"time"

	"uli/hub/jobs"
	"uli/hub/wire"
)

// metricsLog appends one JSON line per usage event to metrics/YYYY-MM-DD.jsonl (UTC day) under the hub directory.
// Events hold counts and timings only. A write error is logged at most once a minute and never reaches a request.
type metricsLog struct {
	dir string

	mu       sync.Mutex
	lastWarn time.Time
}

func (m *metricsLog) emit(at time.Time, event, tester string, fields map[string]any) {
	ev := make(map[string]any, len(fields)+3)
	for k, v := range fields {
		ev[k] = v
	}
	at = at.UTC()
	ev["event"], ev["time"], ev["tester"] = event, at.Format(time.RFC3339), tester
	line, err := json.Marshal(ev)
	if err == nil {
		err = m.append(filepath.Join(m.dir, at.Format("2006-01-02")+".jsonl"), append(line, '\n'))
	}
	if err != nil {
		m.mu.Lock()
		defer m.mu.Unlock()
		if now := time.Now(); now.Sub(m.lastWarn) >= time.Minute {
			m.lastWarn = now
			log.Printf("metrics: not recorded: %v", err)
		}
	}
}

func (m *metricsLog) append(path string, line []byte) error {
	if err := os.MkdirAll(m.dir, 0o700); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	_, err = f.Write(line)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

func (s *Server) recordCreated(j *jobs.Job) {
	s.met.emit(s.now(), "job_created", j.Owner, map[string]any{
		"job": j.ID, "base": j.Base, "rows": j.Dataset.Rows, "labels": j.Dataset.Labels,
		"bytes": j.Dataset.Bytes, "epochs": j.Config.Epochs,
	})
}

// nodeKind is the kind a heartbeat states, uli-node when it states none.
func nodeKind(hb wire.Heartbeat) string {
	if hb.Kind == "" {
		return "uli-node"
	}
	return hb.Kind
}

func (s *Server) recordStarted(j *jobs.Job, hb wire.Heartbeat) {
	s.met.emit(s.now(), "job_started", j.Owner, map[string]any{"job": j.ID, "node": hb.Node, "node_kind": nodeKind(hb)})
}

// recordEnded writes job_ended for a job that has just reached a final state. The error text is never recorded, only a code.
func (s *Server) recordEnded(j *jobs.Job) {
	code, epochs := "", 0
	if j.State == jobs.Failed {
		code = "node_error"
	}
	if j.Dataset.Rows > 0 {
		epochs = j.Progress.MicroSteps / j.Dataset.Rows
	}
	f := map[string]any{
		"job": j.ID, "outcome": string(j.State), "updates": j.Progress.Updates, "examples": j.Progress.MicroSteps,
		"tokens": j.Progress.Tokens, "epochs": epochs, "error_code": code,
	}
	if j.NodeKind != "" {
		f["node_kind"] = j.NodeKind
	} else if n, ok := s.nodes[j.Node]; ok && j.Node != "" { // the caller holds s.mu
		f["node_kind"] = nodeKind(n.Beat)
	}
	s.met.emit(s.now(), "job_ended", j.Owner, f)
}

func (s *Server) emitEval(j *jobs.Job, side string, correct, total int) {
	s.met.emit(s.now(), "eval_recorded", j.Owner, map[string]any{"job": j.ID, "side": side, "correct": correct, "total": total})
}

// chatMeter describes one proxied chat request; finish writes its event once.
type chatMeter struct {
	s                                 *Server
	tester, kind, job, node, nodeKind string
	stream                            bool
	start                             time.Time
	ttfb                              time.Duration
	status                            int
	prompt, completion                *int64
	once                              sync.Once
}

func (c *chatMeter) finish() {
	c.once.Do(func() {
		total := time.Since(c.start)
		if c.ttfb == 0 {
			c.ttfb = total
		}
		f := map[string]any{
			"model_kind": c.kind, "job": c.job, "node": c.node, "status": c.status, "stream": c.stream,
			"prompt_tokens": c.prompt, "completion_tokens": c.completion,
			"ttfb_ms": c.ttfb.Milliseconds(), "total_ms": total.Milliseconds(),
		}
		if c.nodeKind != "" {
			f["node_kind"] = c.nodeKind
		}
		c.s.met.emit(c.s.now(), "chat", c.tester, f)
	})
}

type usageBlock struct {
	Usage *struct {
		Prompt     *int64 `json:"prompt_tokens"`
		Completion *int64 `json:"completion_tokens"`
	} `json:"usage"`
}

func (c *chatMeter) setUsage(raw []byte) {
	var u usageBlock
	if json.Unmarshal(raw, &u) == nil && u.Usage != nil && u.Usage.Prompt != nil && u.Usage.Completion != nil {
		c.prompt, c.completion = u.Usage.Prompt, u.Usage.Completion
	}
}

const maxMeteredBody = 8 << 20

// meteredBody passes the node's bytes through unchanged while reading the usage block from them.
type meteredBody struct {
	io.ReadCloser
	c      *chatMeter
	sse    bool
	buf    []byte // the JSON body so far, or the unfinished SSE line
	capped bool
}

func (b *meteredBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if n > 0 {
		b.feed(p[:n])
	}
	if err == io.EOF {
		b.flush()
	}
	return n, err
}

func (b *meteredBody) feed(p []byte) {
	if !b.sse {
		if !b.capped && len(b.buf)+len(p) <= maxMeteredBody {
			b.buf = append(b.buf, p...)
		} else {
			b.capped = true
			b.buf = nil
		}
		return
	}
	for len(p) > 0 {
		i := bytes.IndexByte(p, '\n')
		if i < 0 {
			if len(b.buf)+len(p) <= maxMeteredBody {
				b.buf = append(b.buf, p...)
			}
			return
		}
		b.buf = append(b.buf, p[:i]...)
		b.line()
		p = p[i+1:]
	}
}

func (b *meteredBody) line() {
	if rest, ok := bytes.CutPrefix(bytes.TrimSpace(b.buf), []byte("data:")); ok && bytes.Contains(rest, []byte(`"usage"`)) {
		b.c.setUsage(rest)
	}
	b.buf = b.buf[:0]
}

func (b *meteredBody) flush() {
	if b.sse {
		if len(b.buf) > 0 {
			b.line()
		}
	} else if len(b.buf) > 0 {
		b.c.setUsage(b.buf)
		b.buf = nil
	}
}

func (b *meteredBody) Close() error {
	err := b.ReadCloser.Close()
	b.c.finish()
	return err
}
