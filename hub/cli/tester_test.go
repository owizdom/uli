package cli

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TK7 of design 0008: uli tester add, list and revoke.

func testerCLI(t *testing.T, dir string, args ...string) result {
	t.Helper()
	env := map[string]string{"HOME": "/nonexistent"}
	return runCLI(t, env, "", append(append([]string{"tester"}, args...), "--dir", dir)...)
}

func sha256Hex(s string) string {
	h := sha256.Sum256([]byte(s))
	return hex.EncodeToString(h[:])
}

// printedKey returns the whitespace-separated token of out whose SHA-256 is in the file, or "".
func printedKey(out, file string) string {
	for _, tok := range strings.Fields(out) {
		if strings.Contains(file, sha256Hex(tok)) {
			return tok
		}
	}
	return ""
}

func TestTK7(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "testers.json")

	add := testerCLI(t, dir, "add", "alice")
	if add.code != 0 {
		t.Fatalf("tester add alice: %+v", add)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("testers.json was not written: %v", err)
	}
	key := printedKey(add.out, string(raw))
	if key == "" {
		t.Fatalf("add printed no token whose SHA-256 is in testers.json\nstdout %q\nfile %s", add.out, raw)
	}
	if strings.Contains(string(raw), key) {
		t.Fatalf("testers.json holds the key itself: %s", raw)
	}
	if !strings.Contains(string(raw), "alice") {
		t.Fatalf("testers.json does not name the tester: %s", raw)
	}
	if fi, err := os.Stat(path); err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("testers.json mode = %v (%v), want 0600", fi.Mode().Perm(), err)
	}
	if strings.Contains(add.errOut, key) {
		t.Fatalf("the key is also on stderr: %q", add.errOut)
	}

	// A second tester gets a different key; the first key is printed nowhere again.
	add2 := testerCLI(t, dir, "add", "bob")
	if add2.code != 0 {
		t.Fatalf("tester add bob: %+v", add2)
	}
	raw, _ = os.ReadFile(path)
	key2 := printedKey(add2.out, string(raw))
	if key2 == "" || key2 == key {
		t.Fatalf("second key %q must be new and found in testers.json (first %q)", key2, key)
	}

	if rv := testerCLI(t, dir, "revoke", "alice"); rv.code != 0 {
		t.Fatalf("tester revoke alice: %+v", rv)
	}
	ls := testerCLI(t, dir, "list")
	if ls.code != 0 {
		t.Fatalf("tester list: %+v", ls)
	}
	for _, k := range []string{key, key2, sha256Hex(key), sha256Hex(key2)} {
		if strings.Contains(ls.out+ls.errOut, k) {
			t.Fatalf("list shows a key or its hash: %q", ls.out)
		}
	}
	var aliceLine, bobLine string
	for _, l := range strings.Split(ls.out, "\n") {
		switch {
		case strings.Contains(l, "alice"):
			aliceLine = l
		case strings.Contains(l, "bob"):
			bobLine = l
		}
	}
	if aliceLine == "" || bobLine == "" {
		t.Fatalf("list does not show both names: %q", ls.out)
	}
	if !strings.Contains(strings.ToLower(aliceLine), "revoked") {
		t.Fatalf("revoked tester line has no state: %q", aliceLine)
	}
	if strings.Contains(strings.ToLower(bobLine), "revoked") {
		t.Fatalf("active tester shown as revoked: %q", bobLine)
	}

	// A name the job name rule refuses is refused, and nothing is added.
	before, _ := os.ReadFile(path)
	for _, bad := range []string{"has space", "../x", "UPPER_and/slash"} {
		r := testerCLI(t, dir, "add", bad)
		if r.code == 0 {
			t.Fatalf("add %q succeeded: %+v", bad, r)
		}
	}
	after, _ := os.ReadFile(path)
	if string(before) != string(after) {
		t.Fatalf("a refused name changed testers.json:\nbefore %s\nafter  %s", before, after)
	}
}
