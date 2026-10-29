package wire_test

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"uli/hub/jobs"
	"uli/hub/wire"
)

func TestHP15_FixturesRoundTrip(t *testing.T) {
	fixtures := []struct {
		file string
		into func() any
	}{
		{"heartbeat.json", func() any { return new(wire.Heartbeat) }},
		{"heartbeat-reply.json", func() any { return new(wire.HeartbeatReply) }},
		{"job.json", func() any { return new(jobs.Job) }},
	}
	for _, f := range fixtures {
		t.Run(f.file, func(t *testing.T) {
			raw, err := os.ReadFile(filepath.Join("..", "testdata", "wire", f.file))
			if err != nil {
				t.Fatal(err)
			}
			v := f.into()
			dec := json.NewDecoder(bytes.NewReader(raw))
			dec.DisallowUnknownFields()
			if err := dec.Decode(v); err != nil {
				t.Fatalf("decode: %v", err)
			}
			out, err := json.Marshal(v)
			if err != nil {
				t.Fatal(err)
			}
			var want, got any
			if err := json.Unmarshal(raw, &want); err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(out, &got); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(want, got) {
				t.Errorf("re-encoded JSON differs:\n got %s\nwant %s", out, raw)
			}
		})
	}
}
