// Package api serves the hub's HTTP routes.
package api

import (
	"net/http"
	"time"

	"uli/hub/store"
)

// Server is the hub's HTTP handler.
type Server struct {
	st     *store.Store
	key    string
	now    func() time.Time
	client *http.Client
}

// New returns a Server over st that accepts the bearer token key, reads time from now and calls nodes through client.
func New(st *store.Store, key string, now func() time.Time, client *http.Client) *Server {
	return &Server{st: st, key: key, now: now, client: client}
}

// ServeHTTP answers 501 until the routes are served.
func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusNotImplemented)
	_, _ = w.Write([]byte(`{"error":{"message":"unimplemented","type":"server_error","code":"unimplemented"}}`))
}
