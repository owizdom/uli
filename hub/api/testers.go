package api

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"time"

	"uli/hub/jobs"
)

const testersFile = "testers.json"

// tester is one line of testers.json. The key itself is never stored.
type tester struct {
	Name    string    `json:"name"`
	SHA256  string    `json:"sha256"`
	Created time.Time `json:"created"`
	Revoked bool      `json:"revoked"`
}

// Tester is the public view of a stored tester, without the key hash.
type Tester struct {
	Name    string
	Created time.Time
	Revoked bool
}

// testerLock serialises writers of testers.json inside one process.
var testerLock sync.Mutex

func readTesters(dir string) ([]tester, error) {
	raw, err := os.ReadFile(filepath.Join(dir, testersFile))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []tester
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("%s: %w", testersFile, err)
	}
	return out, nil
}

func writeTesters(dir string, ts []tester) error {
	raw, err := json.MarshalIndent(ts, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".testers-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(raw); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), filepath.Join(dir, testersFile))
}

// AddTester creates a tester called name in the hub directory dir and returns its key, which is not stored.
// A revoked name is re-issued a new key; an active name is refused.
func AddTester(dir, name string) (string, error) {
	if err := jobs.ValidateName(name); err != nil {
		return "", err
	}
	testerLock.Lock()
	defer testerLock.Unlock()
	ts, err := readTesters(dir)
	if err != nil {
		return "", err
	}
	at := -1
	for i, t := range ts {
		if t.Name == name {
			if !t.Revoked {
				return "", fmt.Errorf("tester %q exists", name)
			}
			at = i
		}
	}
	var b [32]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	key := hex.EncodeToString(b[:])
	sum := sha256.Sum256([]byte(key))
	fresh := tester{Name: name, SHA256: hex.EncodeToString(sum[:]), Created: time.Now().UTC()}
	if at >= 0 {
		ts[at] = fresh // a revoked name gets a new key and stays the same owner
	} else {
		ts = append(ts, fresh)
	}
	if err := writeTesters(dir, ts); err != nil {
		return "", err
	}
	return key, nil
}

// RevokeTester marks the tester called name as revoked; its key stops working on the next request.
func RevokeTester(dir, name string) error {
	testerLock.Lock()
	defer testerLock.Unlock()
	ts, err := readTesters(dir)
	if err != nil {
		return err
	}
	for i := range ts {
		if ts[i].Name == name {
			ts[i].Revoked = true
			return writeTesters(dir, ts)
		}
	}
	return fmt.Errorf("no tester %q", name)
}

// ListTesters returns the testers in dir in the order they were added.
func ListTesters(dir string) ([]Tester, error) {
	ts, err := readTesters(dir)
	if err != nil {
		return nil, err
	}
	out := make([]Tester, 0, len(ts))
	for _, t := range ts {
		out = append(out, Tester{Name: t.Name, Created: t.Created, Revoked: t.Revoked})
	}
	return out, nil
}

// testerCache holds testers.json as last read, keyed by its mtime and size.
type testerCache struct {
	mu   sync.Mutex
	mod  time.Time
	size int64
	set  bool
	list []tester
}

// lookup returns the name of the active tester whose key is key.
func (c *testerCache) lookup(dir, key string) (string, bool) {
	fi, err := os.Stat(filepath.Join(dir, testersFile))
	c.mu.Lock()
	defer c.mu.Unlock()
	if err != nil {
		c.list, c.set = nil, false
		return "", false
	}
	if !c.set || !fi.ModTime().Equal(c.mod) || fi.Size() != c.size {
		ts, err := readTesters(dir)
		if err != nil {
			return "", false
		}
		c.list, c.mod, c.size, c.set = ts, fi.ModTime(), fi.Size(), true
	}
	sum := sha256.Sum256([]byte(key))
	got := hex.EncodeToString(sum[:])
	found := ""
	for _, t := range c.list {
		if subtle.ConstantTimeCompare([]byte(got), []byte(t.SHA256)) == 1 && !t.Revoked {
			found = t.Name
		}
	}
	return found, found != ""
}

type callerKey struct{}

// caller returns the tester name behind r, or "" for the operator.
func caller(r *http.Request) string {
	s, _ := r.Context().Value(callerKey{}).(string)
	return s
}

func withCaller(r *http.Request, who string) *http.Request {
	return r.WithContext(context.WithValue(r.Context(), callerKey{}, who))
}

// visible reports whether who may see job j: the operator sees all, a tester only its own.
func visible(j *jobs.Job, who string) bool { return who == "" || j.Owner == who }
