// Package api serves the hub's HTTP routes.
package api

import (
	"crypto/subtle"
	"encoding/json"
	"io"
	"net/http"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"uli/hub/jobs"
	"uli/hub/routing"
	"uli/hub/store"
)

// Body caps per route, and the most an unread body is discarded for before the answer is sent.
const (
	maxDataset    = 64 << 20
	maxChat       = 1 << 20
	maxHeartbeat  = 1 << 20
	maxControl    = 1 << 20
	maxCheckpoint = 1 << 30
	maxAdapter    = 512 << 20
	maxDrain      = 2 << 30
)

// Server is the hub's HTTP handler. One mutex guards the node registry and every job record.
type Server struct {
	st     *store.Store
	key    string
	now    func() time.Time
	client *http.Client

	mu       sync.Mutex
	dir      string
	met      *metricsLog
	testers  testerCache
	nodes    map[string]routing.Node
	resuming map[string]bool // job ids sent to a new node process whose first report has not arrived
}

// New returns a Server over st that accepts the bearer token key, reads time from now and calls nodes through client.
func New(st *store.Store, key string, now func() time.Time, client *http.Client) *Server {
	srv := &Server{
		st: st, key: key, now: now, client: client,
		dir:   filepath.Dir(filepath.Dir(filepath.Dir(st.DatasetPath("x")))),
		nodes: map[string]routing.Node{}, resuming: map[string]bool{},
	}
	srv.met = &metricsLog{dir: filepath.Join(srv.dir, "metrics")}
	return srv
}

// ServeHTTP checks the key, then dispatches on method and path.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// An unread request body would make the server drop the connection before the client sees the answer.
	body := r.Body
	defer func() { _, _ = io.Copy(io.Discard, io.LimitReader(body, maxDrain)) }()

	who, ok := s.authorized(r)
	if !ok {
		fail(w, http.StatusUnauthorized, "unauthorized", "missing or wrong API key")
		return
	}
	r = withCaller(r, who)
	seg := strings.Split(strings.Trim(r.URL.Path, "/"), "/")
	if len(seg) < 2 || seg[0] != "v1" {
		fail(w, http.StatusNotFound, "not_found", "no such route")
		return
	}
	switch {
	case len(seg) == 2 && seg[1] == "jobs":
		switch r.Method {
		case http.MethodPost:
			s.createJob(w, r)
		case http.MethodGet:
			s.listJobs(w, who)
		default:
			wrongMethod(w)
		}
	case len(seg) == 3 && seg[1] == "jobs":
		if r.Method != http.MethodGet {
			wrongMethod(w)
			return
		}
		s.getJob(w, seg[2], who)
	case len(seg) == 4 && seg[1] == "jobs":
		s.jobAction(w, r, seg[2], seg[3])
	case len(seg) == 2 && seg[1] == "nodes":
		if r.Method != http.MethodGet {
			wrongMethod(w)
			return
		}
		s.listNodes(w, who)
	case len(seg) == 4 && seg[1] == "nodes" && seg[3] == "heartbeat":
		if r.Method != http.MethodPost {
			wrongMethod(w)
			return
		}
		if who != "" {
			fail(w, http.StatusNotFound, "not_found", "no such route")
			return
		}
		s.heartbeat(w, r, seg[2])
	case len(seg) == 3 && seg[1] == "adapters":
		if r.Method != http.MethodGet {
			wrongMethod(w)
			return
		}
		if who != "" {
			fail(w, http.StatusNotFound, "not_found", "no such route")
			return
		}
		s.getAdapter(w, r, seg[2])
	case len(seg) == 3 && seg[1] == "chat" && seg[2] == "completions":
		if r.Method != http.MethodPost {
			wrongMethod(w)
			return
		}
		s.chat(w, r)
	default:
		fail(w, http.StatusNotFound, "not_found", "no such route")
	}
}

func (s *Server) jobAction(w http.ResponseWriter, r *http.Request, ref, action string) {
	method := map[string]string{
		"cancel": http.MethodPost, "eval": http.MethodPost, "adapter": http.MethodPut,
		"dataset": http.MethodGet, "checkpoint": "",
	}
	want, known := method[action]
	if !known {
		fail(w, http.StatusNotFound, "not_found", "no such route")
		return
	}
	if want != "" && r.Method != want {
		wrongMethod(w)
		return
	}
	who := caller(r)
	if who != "" && (action == "dataset" || action == "checkpoint" || action == "adapter") {
		notFound(w)
		return
	}
	switch action {
	case "cancel":
		s.cancelJob(w, ref, who)
	case "eval":
		s.recordEval(w, r, ref)
	case "adapter":
		s.putAdapter(w, r, ref)
	case "dataset":
		s.getDataset(w, r, ref)
	case "checkpoint":
		switch r.Method {
		case http.MethodGet:
			s.getCheckpoint(w, r, ref)
		case http.MethodPut:
			s.putCheckpoint(w, r, ref)
		default:
			wrongMethod(w)
		}
	}
}

// authorized reports who is calling: "" for the operator (the hub key) or a tester's name.
func (s *Server) authorized(r *http.Request) (string, bool) {
	const prefix = "Bearer "
	h := r.Header.Get("Authorization")
	if !strings.HasPrefix(h, prefix) {
		return "", false
	}
	tok := h[len(prefix):]
	if subtle.ConstantTimeCompare([]byte(tok), []byte(s.key)) == 1 {
		return "", true
	}
	return s.testers.lookup(s.dir, tok)
}

// find returns the job whose id or name is ref. The caller holds s.mu.
func (s *Server) find(ref string) *jobs.Job {
	for _, j := range s.st.Jobs() {
		if j.ID == ref || j.Name == ref {
			return j
		}
	}
	return nil
}

// view returns a copy of j with the figures computed at read time. The caller holds s.mu.
func (s *Server) view(j *jobs.Job) jobs.Job {
	v := *j
	v.Progress.Epoch = v.Epoch()
	v.Progress.Percent = v.Percent()
	v.Progress.ElapsedSeconds = 0
	v.Progress.ETASeconds = nil
	if v.StartedAt != nil {
		end := s.now()
		if v.EndedAt != nil {
			end = *v.EndedAt
		}
		v.Progress.ElapsedSeconds = end.Sub(*v.StartedAt).Seconds()
	}
	if v.State == jobs.Training {
		if eta, ok := v.ETA(s.now()); ok {
			sec := eta.Seconds()
			v.Progress.ETASeconds = &sec
		}
	}
	return v
}

// sortedNodes returns the registry in node id order. The caller holds s.mu.
func (s *Server) sortedNodes() []routing.Node {
	out := make([]routing.Node, 0, len(s.nodes))
	for _, n := range s.nodes {
		out = append(out, n)
	}
	sort.Slice(out, func(a, b int) bool { return out[a].Beat.Node < out[b].Beat.Node })
	return out
}

func (s *Server) listNodes(w http.ResponseWriter, who string) {
	type entry struct {
		routing.Node
		Live bool `json:"live"`
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := []entry{}
	mine := map[string]bool{}
	if who != "" {
		for _, j := range s.st.Jobs() {
			if j.Owner == who {
				mine[j.Name] = true
			}
		}
	}
	own := func(names []string) []string {
		keep := []string{}
		for _, a := range names {
			if mine[a] {
				keep = append(keep, a)
			}
		}
		return keep
	}
	for _, n := range s.sortedNodes() {
		if who != "" {
			n.Beat.Job = nil
			n.Beat.Adapters.Stored = own(n.Beat.Adapters.Stored)
			n.Beat.Adapters.Resident = own(n.Beat.Adapters.Resident)
		}
		out = append(out, entry{Node: n, Live: routing.Live(n, s.now())})
	}
	reply(w, http.StatusOK, out)
}

func reply(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func fail(w http.ResponseWriter, status int, code, message string) {
	typ := "invalid_request_error"
	if status >= 500 {
		typ = "server_error"
	}
	reply(w, status, map[string]any{"error": map[string]string{"message": message, "type": typ, "code": code}})
}

func wrongMethod(w http.ResponseWriter) {
	fail(w, http.StatusMethodNotAllowed, "method_not_allowed", "method not allowed on this route")
}

func notFound(w http.ResponseWriter) {
	fail(w, http.StatusNotFound, "job_not_found", "no such job")
}

// readBody reads at most limit bytes of the request body, answering 413 and returning false when it is longer.
func readBody(w http.ResponseWriter, r *http.Request, limit int64) ([]byte, bool) {
	b, err := io.ReadAll(io.LimitReader(r.Body, limit+1))
	if err != nil {
		fail(w, http.StatusBadRequest, "invalid_request", "could not read the request body")
		return nil, false
	}
	if int64(len(b)) > limit {
		fail(w, http.StatusRequestEntityTooLarge, "too_large", "request body is too large")
		return nil, false
	}
	return b, true
}
