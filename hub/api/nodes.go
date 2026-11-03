package api

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"time"

	"uli/hub/jobs"
	"uli/hub/routing"
	"uli/hub/wire"
)

func (s *Server) heartbeat(w http.ResponseWriter, r *http.Request, node string) {
	body, ok := readBody(w, r, maxHeartbeat)
	if !ok {
		return
	}
	var hb wire.Heartbeat
	if err := json.Unmarshal(body, &hb); err != nil {
		fail(w, http.StatusBadRequest, "invalid_request", "heartbeat is not valid JSON: "+err.Error())
		return
	}
	if hb.Node != node || hb.Base == "" || hb.Instance == "" {
		fail(w, http.StatusBadRequest, "invalid_request", "heartbeat needs node (equal to the path), instance and base")
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	n := routing.Node{Beat: hb, SeenAt: now}
	s.nodes[node] = n

	out := wire.HeartbeatReply{Cancel: []string{}}
	if hb.Job != nil {
		if err := s.applyReport(hb); err != nil {
			fail(w, http.StatusInternalServerError, "internal_error", err.Error())
			return
		}
		if j := s.find(hb.Job.ID); j == nil || j.ID != hb.Job.ID || j.State != jobs.Training || j.Node != node {
			out.Cancel = append(out.Cancel, hb.Job.ID)
		}
	}
	if j := routing.NextJob(n, s.st.Jobs()); j != nil {
		a, err := s.assign(j, hb)
		if err != nil {
			fail(w, http.StatusInternalServerError, "internal_error", err.Error())
			return
		}
		out.Assign = a
	}
	reply(w, http.StatusOK, out)
}

// assign moves j onto the node that sent hb, or sends it again after a node restart, and returns the assignment.
// The caller holds s.mu.
func (s *Server) assign(j *jobs.Job, hb wire.Heartbeat) (*wire.Assignment, error) {
	now := s.now()
	switch {
	case j.State == jobs.Queued:
		if err := j.To(jobs.Training, now); err != nil {
			return nil, err
		}
		j.Node, j.Instance, j.NodeKind = hb.Node, hb.Instance, nodeKind(hb)
		j.Anchor = &jobs.Anchor{At: now}
		s.recordStarted(j, hb)
	case j.Instance != hb.Instance:
		j.Instance = hb.Instance
		j.Anchor = &jobs.Anchor{At: now}
		if j.Checkpoint != nil {
			j.Anchor.Updates = j.Checkpoint.Updates
		}
		s.resuming[j.ID] = true
	}
	if err := s.st.SaveJob(j); err != nil {
		return nil, err
	}
	a := &wire.Assignment{
		ID: j.ID, Name: j.Name, Base: j.Base, Config: j.Config,
		Dataset: wire.DatasetRef{SHA256: j.Dataset.SHA256, Bytes: j.Dataset.Bytes, Rows: j.Dataset.Rows},
	}
	if c := j.Checkpoint; c != nil {
		a.Checkpoint = &wire.CheckpointRef{SHA256: c.SHA256, Bytes: c.Bytes, Updates: c.Updates, MicroSteps: c.MicroSteps}
	}
	return a, nil
}

// applyReport records the node's report on its job. The caller holds s.mu.
func (s *Server) applyReport(hb wire.Heartbeat) error {
	rep := hb.Job
	j := s.find(rep.ID)
	if j == nil || j.ID != rep.ID {
		return nil
	}
	changed := false
	if (j.State == jobs.Training || j.State == jobs.Succeeded) && j.Node == hb.Node {
		j.Progress.MicroSteps, j.Progress.Updates, j.Progress.Tokens = rep.MicroSteps, rep.Updates, rep.Tokens
		if from := rep.Losses.From; from >= 1 && from-1 <= len(j.Losses) {
			if s.resuming[j.ID] && j.Instance == hb.Instance {
				j.Resumes = append(j.Resumes, jobs.Resume{At: s.now(), FromUpdates: from - 1})
				delete(s.resuming, j.ID)
			}
			j.Losses = append(j.Losses[:from-1], rep.Losses.Values...)
		}
		changed = true
		if rep.Phase == "ended" && j.State == jobs.Training {
			if err := s.endFromReport(j, rep); err != nil {
				return err
			}
		}
	}
	if rep.DataDeleted && !j.DataDeleted && j.Node == hb.Node {
		j.DataDeleted = true
		changed = true
	}
	if !changed {
		return nil
	}
	return s.st.SaveJob(j)
}

// endFromReport moves a training job to the state the node's outcome names. A succeeded outcome waits for the adapter upload.
func (s *Server) endFromReport(j *jobs.Job, rep *wire.NodeJob) error {
	var to jobs.State
	switch rep.Outcome {
	case "failed":
		to = jobs.Failed
		j.Error = rep.Error
	case "cancelled":
		to = jobs.Cancelled
	default:
		return nil
	}
	if err := j.To(to, s.now()); err != nil {
		return err
	}
	s.recordEnded(j)
	return s.st.DeleteJobFiles(j.ID)
}

// chat routes an OpenAI chat request to a node and streams its answer back.
func (s *Server) chat(w http.ResponseWriter, r *http.Request) {
	meter := &chatMeter{s: s, tester: caller(r), kind: "base", start: time.Now()}
	refuse := func(status int, code, msg string) {
		meter.status = status
		meter.finish()
		fail(w, status, code, msg)
	}
	body, err := io.ReadAll(io.LimitReader(r.Body, maxChat+1))
	if err != nil {
		refuse(http.StatusBadRequest, "invalid_request", "could not read the request body")
		return
	}
	if int64(len(body)) > maxChat {
		refuse(http.StatusRequestEntityTooLarge, "too_large", "request body is too large")
		return
	}
	var req map[string]json.RawMessage
	var model string
	if json.Unmarshal(body, &req) != nil || json.Unmarshal(req["model"], &model) != nil || model == "" {
		refuse(http.StatusBadRequest, "invalid_request", `body must be a chat request with a "model"`)
		return
	}
	meter.stream = bodyStreams(req)
	base, adapter, _ := strings.Cut(model, ":")
	if strings.Contains(model, ":") && jobs.ValidateName(adapter) != nil {
		refuse(http.StatusBadRequest, "invalid_name", "not a valid adapter id")
		return
	}
	if adapter != "" {
		meter.kind = "adapter"
	}

	s.mu.Lock()
	system, adapterJob := "", ""
	if adapter != "" {
		rec, _, found := s.st.Adapter(adapter)
		if who := caller(r); found && who != "" {
			if j := s.find(rec.Job); j == nil || j.Owner != who {
				found = false
			}
		}
		if !found || rec.Base != base {
			defer s.mu.Unlock()
			if j := s.find(adapter); j != nil && visible(j, caller(r)) && (j.State == jobs.Queued || j.State == jobs.Training) {
				refuse(http.StatusConflict, "adapter_training", "the adapter's job has not succeeded")
				return
			}
			refuse(http.StatusNotFound, "adapter_not_found", "no such adapter for this base")
			return
		}
		system, adapterJob = rec.System, rec.Job
	}
	meter.job = adapterJob
	node, cached, err := routing.Route(s.sortedNodes(), base, adapter, s.now())
	s.mu.Unlock()
	if err != nil {
		refuse(http.StatusServiceUnavailable, "no_node_for_model", "no live node holds "+base)
		return
	}
	meter.node, meter.nodeKind = node.Beat.Node, nodeKind(node.Beat)
	target, err := url.Parse(node.Beat.URL)
	if err != nil || target.Host == "" {
		refuse(http.StatusBadGateway, "node_unreachable", "the node's URL is not usable")
		return
	}

	if system != "" {
		if body, err = withSystem(req, system); err != nil {
			meter.node, meter.nodeKind = "", ""
			refuse(http.StatusBadRequest, "invalid_request", err.Error())
			return
		}
	}
	r.Body = nopCloser{bytes.NewReader(body)}
	r.ContentLength = int64(len(body))
	proxy := &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(target)
			pr.Out.URL.Path = "/v1/chat/completions"
			pr.Out.URL.RawPath = ""
			pr.Out.Header.Del("Authorization")
		},
		FlushInterval: -1,
		ModifyResponse: func(res *http.Response) error {
			res.Header.Set("Uli-Node", node.Beat.Node)
			res.Header.Set("Uli-Adapter-Cached", strconv.FormatBool(cached))
			meter.status, meter.ttfb = res.StatusCode, max(time.Since(meter.start), time.Nanosecond)
			res.Body = &meteredBody{ReadCloser: res.Body, c: meter, sse: strings.HasPrefix(res.Header.Get("Content-Type"), "text/event-stream")}
			return nil
		},
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, err error) {
			meter.status = http.StatusBadGateway
			meter.finish()
			fail(w, http.StatusBadGateway, "node_unreachable", "the node did not answer: "+err.Error())
		},
	}
	if s.client != nil && s.client.Transport != nil {
		proxy.Transport = s.client.Transport
	}
	proxy.ServeHTTP(w, r)
}

// bodyStreams reports whether the chat request asked for a streamed answer.
func bodyStreams(req map[string]json.RawMessage) bool {
	var on bool
	return json.Unmarshal(req["stream"], &on) == nil && on
}

type nopCloser struct{ *bytes.Reader }

func (nopCloser) Close() error { return nil }

// withSystem returns the request body with a system message first, unless a message already has that role.
func withSystem(req map[string]json.RawMessage, system string) ([]byte, error) {
	var msgs []json.RawMessage
	if raw, ok := req["messages"]; ok {
		if err := json.Unmarshal(raw, &msgs); err != nil {
			return nil, err
		}
	}
	for _, m := range msgs {
		var role struct {
			Role string `json:"role"`
		}
		if json.Unmarshal(m, &role) == nil && role.Role == "system" {
			return json.Marshal(req)
		}
	}
	first, err := json.Marshal(map[string]string{"role": "system", "content": system})
	if err != nil {
		return nil, err
	}
	merged, err := json.Marshal(append([]json.RawMessage{first}, msgs...))
	if err != nil {
		return nil, err
	}
	req["messages"] = merged
	return json.Marshal(req)
}
