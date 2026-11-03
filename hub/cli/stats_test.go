package cli

import (
	"encoding/csv"
	"encoding/json"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

// Test MX6 of design 0009: uli stats on the fixture directory testdata/metrics.
//
// Conventions the fixture pins:
//   - percentiles are nearest-rank, the ceil(q*n)-th smallest, over chats with status below 400;
//   - chats_base and chats_adapter count every request including failed ones; chats_failed counts status 400 and above;
//   - chats_tokens_unknown counts requests with status below 400 whose tokens are null; prompt and completion tokens sum the known ones;
//   - training_hours is the sum of job_ended minus job_started over jobs that have both in range;
//   - median_queue_wait_seconds is the median of job_started minus job_created, 0 when no job started;
//   - active_testers counts named testers with any event in range, the operator (tester "") is not counted;
//   - the operator has a row with tester "" in JSON and CSV, and rows exist only for testers with events in range;
//   - without --from and --to the range is the first and last day that has a file.

type totals map[string]float64

// UnmarshalJSON keeps the numeric totals and skips lists such as evals and null accuracies,
// so the same report decodes here and in TestMX6Accuracy.
func (t *totals) UnmarshalJSON(b []byte) error {
	var raw map[string]any
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	m := totals{}
	for k, v := range raw {
		if f, ok := v.(float64); ok {
			m[k] = f
		}
	}
	*t = m
	return nil
}

type testerRow struct {
	name string
	t    totals
}

type parsedStats struct {
	from, to string
	testers  []testerRow
	total    totals
	daily    map[string]totals
}

var totalKeys = []string{
	"active_testers", "jobs_created", "jobs_succeeded", "jobs_failed", "jobs_cancelled", "examples_trained", "tokens_trained",
	"training_hours", "median_queue_wait_seconds", "chats_base", "chats_adapter", "chats_failed", "prompt_tokens",
	"completion_tokens", "chats_tokens_unknown", "ttfb_p50_ms", "ttfb_p95_ms",
}

func runStats(t *testing.T, args ...string) result {
	t.Helper()
	return runCLI(t, nil, "", append([]string{"stats", "--dir", "testdata/metrics"}, args...)...)
}

func statsJSON(t *testing.T, args ...string) parsedStats {
	t.Helper()
	r := runStats(t, append(args, "--format", "json")...)
	if r.code != 0 {
		t.Fatalf("uli stats %v: exit %d, stderr %q", args, r.code, r.errOut)
	}
	var raw struct {
		From    string                       `json:"from"`
		To      string                       `json:"to"`
		Testers []map[string]json.RawMessage `json:"testers"`
		Total   totals                       `json:"total"`
		Daily   []struct {
			Date  string `json:"date"`
			Total totals `json:"total"`
		} `json:"daily"`
	}
	if err := json.Unmarshal([]byte(r.out), &raw); err != nil {
		t.Fatalf("uli stats %v: stdout is not the JSON report: %v\n%s", args, err, r.out)
	}
	p := parsedStats{from: raw.From, to: raw.To, total: raw.Total, daily: map[string]totals{}}
	for _, row := range raw.Testers {
		var name string
		if err := json.Unmarshal(row["tester"], &name); err != nil {
			t.Fatalf("tester row without a tester name: %v", row)
		}
		tt := totals{}
		for k, v := range row {
			var f float64
			if k != "tester" && json.Unmarshal(v, &f) == nil {
				tt[k] = f
			}
		}
		p.testers = append(p.testers, testerRow{name, tt})
	}
	for _, d := range raw.Daily {
		p.daily[d.Date] = d.Total
	}
	return p
}

func wantTotals(t *testing.T, label string, got totals, want totals) {
	t.Helper()
	for _, k := range totalKeys {
		w, ok := want[k]
		if !ok {
			continue
		}
		g, present := got[k]
		if !present || math.Abs(g-w) > 1e-9 {
			t.Errorf("%s: %s = %v (present %v), want %v", label, k, g, present, w)
		}
	}
}

func rowFor(t *testing.T, p parsedStats, name string) totals {
	t.Helper()
	for _, r := range p.testers {
		if r.name == name {
			return r.t
		}
	}
	t.Fatalf("no row for tester %q in %v", name, p.testers)
	return nil
}

var fullAlice = totals{"jobs_created": 3, "jobs_succeeded": 1, "jobs_failed": 1, "jobs_cancelled": 1, "examples_trained": 150,
	"tokens_trained": 7500, "training_hours": 1.75, "median_queue_wait_seconds": 120, "chats_base": 2, "chats_adapter": 2,
	"chats_failed": 1, "prompt_tokens": 30, "completion_tokens": 15, "chats_tokens_unknown": 1, "ttfb_p50_ms": 300, "ttfb_p95_ms": 300}
var fullBob = totals{"jobs_created": 2, "jobs_succeeded": 1, "jobs_failed": 0, "jobs_cancelled": 1, "examples_trained": 200,
	"tokens_trained": 10000, "training_hours": 1.5, "median_queue_wait_seconds": 30, "chats_base": 1, "chats_adapter": 1,
	"chats_failed": 0, "prompt_tokens": 15, "completion_tokens": 7, "chats_tokens_unknown": 0, "ttfb_p50_ms": 200, "ttfb_p95_ms": 200}
var fullOperator = totals{"jobs_created": 1, "jobs_succeeded": 1, "examples_trained": 50, "tokens_trained": 1000,
	"training_hours": 0.5, "median_queue_wait_seconds": 90, "chats_base": 0, "chats_adapter": 0, "chats_failed": 0}
var fullTotal = totals{"active_testers": 2, "jobs_created": 6, "jobs_succeeded": 3, "jobs_failed": 1, "jobs_cancelled": 2,
	"examples_trained": 400, "tokens_trained": 18500, "training_hours": 3.75, "median_queue_wait_seconds": 90, "chats_base": 3,
	"chats_adapter": 3, "chats_failed": 1, "prompt_tokens": 45, "completion_tokens": 22, "chats_tokens_unknown": 1,
	"ttfb_p50_ms": 200, "ttfb_p95_ms": 300}

func TestMX6Full(t *testing.T) {
	p := statsJSON(t)
	if p.from != "2026-11-01" || p.to != "2026-11-03" {
		t.Errorf("range = %s to %s, want 2026-11-01 to 2026-11-03", p.from, p.to)
	}
	if len(p.testers) != 3 {
		t.Fatalf("tester rows = %v, want alice, bob and the operator", p.testers)
	}
	wantTotals(t, "alice", rowFor(t, p, "alice"), fullAlice)
	wantTotals(t, "bob", rowFor(t, p, "bob"), fullBob)
	wantTotals(t, "operator", rowFor(t, p, ""), fullOperator)
	wantTotals(t, "total", p.total, fullTotal)
}

func TestMX6Ranges(t *testing.T) {
	p := statsJSON(t, "--to", "2026-11-02")
	if p.from != "2026-11-01" || p.to != "2026-11-02" {
		t.Errorf("range = %s to %s, want 2026-11-01 to 2026-11-02", p.from, p.to)
	}
	wantTotals(t, "to alice", rowFor(t, p, "alice"), totals{"jobs_created": 3, "jobs_succeeded": 1, "jobs_failed": 1, "jobs_cancelled": 1,
		"examples_trained": 150, "tokens_trained": 7500, "training_hours": 1.75, "median_queue_wait_seconds": 120,
		"chats_base": 1, "chats_adapter": 0, "chats_failed": 0, "prompt_tokens": 10, "completion_tokens": 5,
		"chats_tokens_unknown": 0, "ttfb_p50_ms": 100, "ttfb_p95_ms": 100})
	wantTotals(t, "to total", p.total, totals{"active_testers": 2, "jobs_created": 6, "jobs_succeeded": 3, "jobs_failed": 1,
		"jobs_cancelled": 2, "examples_trained": 400, "tokens_trained": 18500, "training_hours": 3.75,
		"median_queue_wait_seconds": 90, "chats_base": 1, "chats_adapter": 0, "chats_failed": 0, "prompt_tokens": 10,
		"completion_tokens": 5, "chats_tokens_unknown": 0, "ttfb_p50_ms": 100, "ttfb_p95_ms": 100})

	p = statsJSON(t, "--from", "2026-11-03")
	if p.from != "2026-11-03" || p.to != "2026-11-03" {
		t.Errorf("range = %s to %s, want 2026-11-03 to 2026-11-03", p.from, p.to)
	}
	if len(p.testers) != 2 {
		t.Fatalf("tester rows = %v, want alice and bob only", p.testers)
	}
	wantTotals(t, "from alice", rowFor(t, p, "alice"), totals{"jobs_created": 0, "tokens_trained": 0, "chats_base": 1, "chats_adapter": 2,
		"chats_failed": 1, "prompt_tokens": 20, "completion_tokens": 10, "chats_tokens_unknown": 1, "ttfb_p50_ms": 300, "ttfb_p95_ms": 300})
	wantTotals(t, "from total", p.total, totals{"active_testers": 2, "jobs_created": 0, "jobs_succeeded": 0, "examples_trained": 0,
		"tokens_trained": 0, "training_hours": 0, "median_queue_wait_seconds": 0, "chats_base": 2, "chats_adapter": 3,
		"chats_failed": 1, "prompt_tokens": 35, "completion_tokens": 17, "chats_tokens_unknown": 1, "ttfb_p50_ms": 200, "ttfb_p95_ms": 300})

	p = statsJSON(t, "--from", "2026-11-02", "--to", "2026-11-02")
	wantTotals(t, "one day", p.total, totals{"jobs_created": 3, "jobs_succeeded": 1, "jobs_cancelled": 2, "examples_trained": 60,
		"tokens_trained": 1500, "chats_base": 1, "chats_adapter": 0})
}

func TestMX6Daily(t *testing.T) {
	p := statsJSON(t, "--daily")
	wantTotals(t, "full total with --daily", p.total, fullTotal)
	if len(p.daily) != 3 {
		t.Fatalf("daily = %v, want the days 2026-11-01, 2026-11-02 and 2026-11-03", p.daily)
	}
	wantTotals(t, "day 1", p.daily["2026-11-01"], totals{"jobs_created": 3, "jobs_succeeded": 2, "jobs_failed": 1,
		"examples_trained": 340, "tokens_trained": 17000, "chats_base": 0, "chats_adapter": 0})
	wantTotals(t, "day 2", p.daily["2026-11-02"], totals{"jobs_created": 3, "jobs_succeeded": 1, "jobs_cancelled": 2,
		"examples_trained": 60, "tokens_trained": 1500, "chats_base": 1, "chats_adapter": 0})
	wantTotals(t, "day 3", p.daily["2026-11-03"], totals{"jobs_created": 0, "tokens_trained": 0, "chats_base": 2, "chats_adapter": 3,
		"chats_failed": 1, "prompt_tokens": 35})
	if q := statsJSON(t); len(q.daily) != 0 {
		t.Errorf("without --daily the JSON has daily = %v, want none", q.daily)
	}
}

func TestMX6Table(t *testing.T) {
	r := runStats(t, "--format", "table")
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	rows := map[string][]string{}
	for _, line := range strings.Split(r.out, "\n") {
		if f := strings.Fields(line); len(f) > 0 {
			rows[f[0]] = f
		}
	}
	for name, want := range map[string]totals{"alice": fullAlice, "bob": fullBob, "total": fullTotal} {
		f, ok := rows[name]
		if !ok {
			t.Fatalf("table has no row starting with %q:\n%s", name, r.out)
		}
		for _, k := range []string{"jobs_created", "examples_trained", "tokens_trained", "training_hours", "median_queue_wait_seconds",
			"prompt_tokens", "completion_tokens", "ttfb_p50_ms", "ttfb_p95_ms"} {
			cell := strconv.FormatFloat(want[k], 'f', -1, 64)
			found := false
			for _, c := range f[1:] {
				if c == cell {
					found = true
				}
			}
			if !found {
				t.Errorf("table row %q lacks the %s value %s: %v", name, k, cell, f)
			}
		}
	}
	if !strings.Contains(r.out, "2026-11-01") || !strings.Contains(r.out, "2026-11-03") {
		t.Errorf("table does not state the range:\n%s", r.out)
	}
}

func TestMX6CSV(t *testing.T) {
	r := runStats(t, "--format", "csv")
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	recs, err := csv.NewReader(strings.NewReader(r.out)).ReadAll()
	if err != nil || len(recs) != 5 {
		t.Fatalf("csv = %q, %v, want a header and rows for alice, bob, the operator and total", r.out, err)
	}
	head := recs[0]
	if head[0] != "tester" {
		t.Fatalf("csv header = %v, want tester first", head)
	}
	col := map[string]int{}
	for i, h := range head {
		col[h] = i
	}
	rows := map[string][]string{}
	for _, rec := range recs[1:] {
		rows[rec[0]] = rec
	}
	for name, want := range map[string]totals{"alice": fullAlice, "bob": fullBob, "": fullOperator, "total": fullTotal} {
		rec, ok := rows[name]
		if !ok {
			t.Fatalf("csv has no row for %q: %q", name, r.out)
		}
		for _, k := range totalKeys {
			w, has := want[k]
			if !has {
				continue
			}
			i, ok := col[k]
			if !ok {
				t.Fatalf("csv header %v lacks %s", head, k)
			}
			g, err := strconv.ParseFloat(rec[i], 64)
			if err != nil || math.Abs(g-w) > 1e-9 {
				t.Errorf("csv row %q %s = %q, want %v", name, k, rec[i], w)
			}
		}
	}
}

func TestMX6Errors(t *testing.T) {
	notStats := func(r result) {
		t.Helper()
		if strings.Contains(r.errOut, "unknown command") {
			t.Fatalf("stats is not a command yet: %q", r.errOut)
		}
	}
	notStats(runStats(t))
	if r := runCLI(t, nil, "", "stats", "--dir", t.TempDir()+"/missing", "--format", "json"); r.code == 0 {
		t.Errorf("a missing directory exited 0, stdout %q", r.out)
	}
	if r := runStats(t, "--format", "xml"); r.code == 0 {
		t.Errorf("an unknown format exited 0, stdout %q", r.out)
	}
	if r := runStats(t, "--from", "yesterday"); r.code == 0 {
		t.Errorf("a bad date exited 0, stdout %q", r.out)
	}
	if _, err := os.Stat("testdata/metrics/2026-11-01.jsonl"); err != nil {
		t.Fatalf("fixture missing: %v", err)
	}
}

// Test MX6Accuracy (D5): the latest eval_recorded per job and side, and accuracy over jobs that have both sides.
// A side with no eval is null. With no job holding both sides the accuracies are null. Accuracy is a fraction, 0.85 not 85.

type evalRow struct {
	Job            string `json:"job"`
	AdapterCorrect *int   `json:"adapter_correct"`
	AdapterTotal   *int   `json:"adapter_total"`
	BaseCorrect    *int   `json:"base_correct"`
	BaseTotal      *int   `json:"base_total"`
}

type accRow struct {
	Tester          string    `json:"tester"`
	Evals           []evalRow `json:"evals"`
	AdapterAccuracy *float64  `json:"adapter_accuracy"`
	BaseAccuracy    *float64  `json:"base_accuracy"`
}

func iptr(i int) *int { return &i }

func checkAcc(t *testing.T, label string, got accRow, wantEvals []evalRow, ad, base *float64) {
	t.Helper()
	if len(got.Evals) != len(wantEvals) {
		t.Errorf("%s: evals = %+v, want %d entries", label, got.Evals, len(wantEvals))
	} else {
		for i, w := range wantEvals {
			g := got.Evals[i]
			if g.Job != w.Job || !eqInt(g.AdapterCorrect, w.AdapterCorrect) || !eqInt(g.AdapterTotal, w.AdapterTotal) ||
				!eqInt(g.BaseCorrect, w.BaseCorrect) || !eqInt(g.BaseTotal, w.BaseTotal) {
				t.Errorf("%s: evals[%d] = %+v, want %+v", label, i, g, w)
			}
		}
	}
	if !eqF(got.AdapterAccuracy, ad) || !eqF(got.BaseAccuracy, base) {
		t.Errorf("%s: accuracy adapter %v base %v, want %v and %v", label, got.AdapterAccuracy, got.BaseAccuracy, ad, base)
	}
}

func eqInt(a, b *int) bool { return (a == nil) == (b == nil) && (a == nil || *a == *b) }
func eqF(a, b *float64) bool {
	return (a == nil) == (b == nil) && (a == nil || math.Abs(*a-*b) < 1e-9)
}
func fptr(f float64) *float64 { return &f }

func TestMX6Accuracy(t *testing.T) {
	r := runStats(t, "--format", "json")
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	var rep struct {
		Testers []accRow `json:"testers"`
		Total   accRow   `json:"total"`
	}
	if err := json.Unmarshal([]byte(r.out), &rep); err != nil {
		t.Fatalf("not JSON: %v\n%s", err, r.out)
	}
	byName := map[string]accRow{}
	for _, x := range rep.Testers {
		byName[x.Tester] = x
	}
	j1 := evalRow{"j1", iptr(9), iptr(10), iptr(6), iptr(10)} // latest adapter eval (9/10) replaces the earlier 5/10
	j2 := evalRow{Job: "j2", AdapterCorrect: iptr(3), AdapterTotal: iptr(10)}
	j4 := evalRow{"j4", iptr(8), iptr(10), iptr(4), iptr(10)}
	checkAcc(t, "alice", byName["alice"], []evalRow{j1, j2}, fptr(0.9), fptr(0.6))
	checkAcc(t, "bob", byName["bob"], []evalRow{j4}, fptr(0.8), fptr(0.4))
	checkAcc(t, "operator", byName[""], nil, nil, nil)
	checkAcc(t, "total", rep.Total, []evalRow{j1, j2, j4}, fptr(0.85), fptr(0.5))

	// Date range: with --to 2026-11-01 only the earlier 5/10 adapter eval of j1 exists, so no job has both sides.
	r = runStats(t, "--format", "json", "--to", "2026-11-01")
	var early struct {
		Total accRow `json:"total"`
	}
	if r.code != 0 || json.Unmarshal([]byte(r.out), &early) != nil {
		t.Fatalf("--to 2026-11-01: exit %d %q", r.code, r.out)
	}
	checkAcc(t, "total to day 1", early.Total, []evalRow{{Job: "j1", AdapterCorrect: iptr(5), AdapterTotal: iptr(10)}}, nil, nil)

	// Table: the figures appear as 0.9 / 0.6 for alice and 0.85 / 0.5 for the total row.
	tab := runStats(t, "--format", "table")
	for name, want := range map[string][]string{"alice": {"0.9", "0.6"}, "bob": {"0.8", "0.4"}, "total": {"0.85", "0.5"}} {
		var fields []string
		for _, line := range strings.Split(tab.out, "\n") {
			if f := strings.Fields(line); len(f) > 0 && f[0] == name {
				fields = f
			}
		}
		for _, w := range want {
			found := false
			for _, c := range fields {
				found = found || c == w
			}
			if !found {
				t.Errorf("table row %q lacks accuracy %s: %v", name, w, fields)
			}
		}
	}

	// CSV: columns adapter_accuracy and base_accuracy; an empty cell is null.
	recs, err := csv.NewReader(strings.NewReader(runStats(t, "--format", "csv").out)).ReadAll()
	if err != nil || len(recs) < 2 {
		t.Fatalf("csv unreadable: %v", err)
	}
	col := map[string]int{}
	for i, h := range recs[0] {
		col[h] = i
	}
	ai, aok := col["adapter_accuracy"]
	bi, bok := col["base_accuracy"]
	if !aok || !bok {
		t.Fatalf("csv header %v lacks adapter_accuracy and base_accuracy", recs[0])
	}
	want := map[string][2]string{"alice": {"0.9", "0.6"}, "bob": {"0.8", "0.4"}, "": {"", ""}, "total": {"0.85", "0.5"}}
	for _, rec := range recs[1:] {
		if w, ok := want[rec[0]]; ok && (rec[ai] != w[0] || rec[bi] != w[1]) {
			t.Errorf("csv row %q accuracy = %q, %q, want %q, %q", rec[0], rec[ai], rec[bi], w[0], w[1])
		}
	}
}

// MX13: the per-node-kind split of tokens_trained, training_hours, chats_base and chats_adapter.
// Fixture: jobs j1 and j4 and the chats on n1 for alice at 11-02 16:00 and 11-03 09:00 and for bob's adapter chat
// carry node_kind darkbloom-provider; every other event that names a node says uli-node, and events without a node say nothing.
// Alice's 503 chat at 11-03 09:02 names no node, so under D11 it counts in no per-kind figure.
type kindSplit map[string]map[string]float64

var (
	darkAlice = map[string]float64{"tokens_trained": 5000, "training_hours": 1, "chats_base": 1, "chats_adapter": 1}
	liteAlice = map[string]float64{"tokens_trained": 2500, "training_hours": 0.75, "chats_base": 0, "chats_adapter": 1}
	darkBob   = map[string]float64{"tokens_trained": 10000, "training_hours": 1.5, "chats_base": 0, "chats_adapter": 1}
	liteBob   = map[string]float64{"tokens_trained": 0, "training_hours": 0, "chats_base": 1, "chats_adapter": 0}
	liteOp    = map[string]float64{"tokens_trained": 1000, "training_hours": 0.5, "chats_base": 0, "chats_adapter": 0}
	darkTotal = map[string]float64{"tokens_trained": 15000, "training_hours": 2.5, "chats_base": 1, "chats_adapter": 2}
	liteTotal = map[string]float64{"tokens_trained": 3500, "training_hours": 1.25, "chats_base": 1, "chats_adapter": 1}
)

func checkKinds(t *testing.T, label string, got kindSplit, want kindSplit) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: by_node_kind has kinds %v, want %v", label, got, want)
	}
	for kind, w := range want {
		for k, wv := range w {
			g, ok := got[kind][k]
			if !ok || math.Abs(g-wv) > 1e-9 {
				t.Errorf("%s: by_node_kind[%s].%s = %v (present %v), want %v", label, kind, k, g, ok, wv)
			}
		}
	}
}

func TestMX13Stats(t *testing.T) {
	r := runStats(t, "--format", "json")
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	var raw struct {
		Testers []struct {
			Tester     string    `json:"tester"`
			ByNodeKind kindSplit `json:"by_node_kind"`
		} `json:"testers"`
		Total struct {
			ByNodeKind kindSplit `json:"by_node_kind"`
		} `json:"total"`
	}
	if err := json.Unmarshal([]byte(r.out), &raw); err != nil {
		t.Fatalf("stdout is not the JSON report: %v\n%s", err, r.out)
	}
	checkKinds(t, "total", raw.Total.ByNodeKind, kindSplit{"darkbloom-provider": darkTotal, "uli-node": liteTotal})
	want := map[string]kindSplit{
		"alice": {"darkbloom-provider": darkAlice, "uli-node": liteAlice},
		"bob":   {"darkbloom-provider": darkBob, "uli-node": liteBob},
		"":      {"uli-node": liteOp},
	}
	if len(raw.Testers) != len(want) {
		t.Fatalf("testers = %d, want %d", len(raw.Testers), len(want))
	}
	for _, row := range raw.Testers {
		checkKinds(t, "tester "+row.Tester, row.ByNodeKind, want[row.Tester])
	}
}

func TestMX13Table(t *testing.T) {
	r := runStats(t, "--format", "table")
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	dark, lite := -1, -1
	for i, line := range strings.Split(r.out, "\n") {
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		switch f[0] {
		case "darkbloom-provider":
			if dark < 0 {
				dark = i
				for _, cell := range []string{"15000", "2.5"} {
					if !strings.Contains(" "+strings.Join(f[1:], " ")+" ", " "+cell+" ") {
						t.Errorf("darkbloom-provider line lacks %s: %v", cell, f)
					}
				}
			}
		case "uli-node":
			if lite < 0 {
				lite = i
			}
		}
	}
	if dark < 0 || lite < 0 || dark > lite {
		t.Errorf("table must list darkbloom-provider (line %d) before uli-node (line %d):\n%s", dark, lite, r.out)
	}
}

func TestMX13CSV(t *testing.T) {
	r := runStats(t, "--format", "csv")
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	recs, err := csv.NewReader(strings.NewReader(r.out)).ReadAll()
	if err != nil || len(recs) != 5 {
		t.Fatalf("csv = %q, %v", r.out, err)
	}
	var kindCols []string
	for _, k := range []string{"darkbloom_provider", "uli_node"} {
		for _, m := range []string{"tokens_trained", "training_hours", "chats_base", "chats_adapter"} {
			kindCols = append(kindCols, k+"_"+m)
		}
	}
	col := map[string]int{}
	for i, h := range recs[0] {
		col[h] = i
	}
	for n, c := range kindCols {
		i, ok := col[c]
		if !ok {
			t.Fatalf("csv header %v lacks %s", recs[0], c)
		}
		if i != col["date"]+1+n {
			t.Errorf("%s is column %d, want %d (after date, in order)", c, i, col["date"]+1+n)
		}
	}
	zero := map[string]float64{}
	pick := func(d, l map[string]float64) map[string]float64 {
		m := map[string]float64{}
		for _, p := range []struct {
			pre string
			v   map[string]float64
		}{{"darkbloom_provider_", d}, {"uli_node_", l}} {
			for k, v := range p.v {
				m[p.pre+k] = v
			}
		}
		return m
	}
	want := map[string]map[string]float64{
		"alice": pick(darkAlice, liteAlice), "bob": pick(darkBob, liteBob), "": pick(zero, liteOp), "total": pick(darkTotal, liteTotal),
	}
	for _, rec := range recs[1:] {
		w, ok := want[rec[0]]
		if !ok {
			continue
		}
		for _, c := range kindCols {
			g, err := strconv.ParseFloat(rec[col[c]], 64)
			if err != nil || math.Abs(g-w[c]) > 1e-9 {
				t.Errorf("csv row %q %s = %q, want %v", rec[0], c, rec[col[c]], w[c])
			}
		}
	}
}

// fullReport decodes the per-kind split that the totals-only parse skips.
type fullReport struct {
	Total struct {
		ByNodeKind kindSplit `json:"by_node_kind"`
	} `json:"total"`
	Daily []struct {
		Date  string `json:"date"`
		Total struct {
			ByNodeKind kindSplit `json:"by_node_kind"`
		} `json:"total"`
	} `json:"daily"`
}

func statsDir(t *testing.T, dir string, args ...string) result {
	t.Helper()
	return runCLI(t, nil, "", append([]string{"stats", "--dir", "testdata/" + dir}, args...)...)
}

func statsDirJSON(t *testing.T, dir string, args ...string) (parsedStats, fullReport) {
	t.Helper()
	r := statsDir(t, dir, append(args, "--format", "json")...)
	if r.code != 0 {
		t.Fatalf("uli stats %s %v: exit %d, stderr %q", dir, args, r.code, r.errOut)
	}
	var raw struct {
		From    string                       `json:"from"`
		To      string                       `json:"to"`
		Testers []map[string]json.RawMessage `json:"testers"`
		Total   totals                       `json:"total"`
		Daily   []struct {
			Date  string `json:"date"`
			Total totals `json:"total"`
		} `json:"daily"`
	}
	var full fullReport
	if err := json.Unmarshal([]byte(r.out), &raw); err != nil {
		t.Fatalf("stdout is not the JSON report: %v\n%s", err, r.out)
	}
	if err := json.Unmarshal([]byte(r.out), &full); err != nil {
		t.Fatalf("stdout is not the JSON report: %v\n%s", err, r.out)
	}
	p := parsedStats{from: raw.From, to: raw.To, total: raw.Total, daily: map[string]totals{}}
	for _, d := range raw.Daily {
		p.daily[d.Date] = d.Total
	}
	return p, full
}

func kindVal(s kindSplit, kind, key string) float64 { return s[kind][key] } // absent means 0

// MX16: a job started on one UTC day and ended on the next counts its hours, tokens and kind on the end day.
// Fixture metrics-cross: job j1 started 2026-11-01 23:00 and ended 2026-11-02 01:30 on a darkbloom-provider node, 40 examples, 2000 tokens.
func TestMX16Daily(t *testing.T) {
	p, full := statsDirJSON(t, "metrics-cross", "--daily")
	wantTotals(t, "total", p.total, totals{"training_hours": 2.5, "tokens_trained": 2000, "examples_trained": 40, "jobs_succeeded": 1})
	wantTotals(t, "start day", p.daily["2026-11-01"], totals{"training_hours": 0, "tokens_trained": 0, "examples_trained": 0})
	wantTotals(t, "end day", p.daily["2026-11-02"], totals{"training_hours": 2.5, "tokens_trained": 2000, "examples_trained": 40, "jobs_succeeded": 1})
	for _, d := range full.Daily {
		switch d.Date {
		case "2026-11-01":
			if h, tk := kindVal(d.Total.ByNodeKind, "darkbloom-provider", "training_hours"), kindVal(d.Total.ByNodeKind, "darkbloom-provider", "tokens_trained"); h != 0 || tk != 0 {
				t.Errorf("start day darkbloom-provider hours %v tokens %v, want 0 and 0", h, tk)
			}
		case "2026-11-02":
			if h, tk := kindVal(d.Total.ByNodeKind, "darkbloom-provider", "training_hours"), kindVal(d.Total.ByNodeKind, "darkbloom-provider", "tokens_trained"); h != 2.5 || tk != 2000 {
				t.Errorf("end day darkbloom-provider hours %v tokens %v, want 2.5 and 2000", h, tk)
			}
			if _, bad := d.Total.ByNodeKind["uli-node"]; bad {
				t.Errorf("end day by_node_kind has uli-node: %v", d.Total.ByNodeKind)
			}
		}
	}
	if len(full.Daily) != 2 {
		t.Errorf("daily rows = %d, want 2", len(full.Daily))
	}
}

func TestMX16From(t *testing.T) {
	p, full := statsDirJSON(t, "metrics-cross", "--from", "2026-11-02")
	wantTotals(t, "from the end day", p.total, totals{"training_hours": 2.5, "tokens_trained": 2000, "examples_trained": 40, "jobs_succeeded": 1})
	if h := kindVal(full.Total.ByNodeKind, "darkbloom-provider", "training_hours"); h != 2.5 {
		t.Errorf("from the end day darkbloom-provider hours = %v, want 2.5 (%v)", h, full.Total.ByNodeKind)
	}
	if tk := kindVal(full.Total.ByNodeKind, "darkbloom-provider", "tokens_trained"); tk != 2000 {
		t.Errorf("from the end day darkbloom-provider tokens = %v, want 2000", tk)
	}
	q, _ := statsDirJSON(t, "metrics-cross", "--to", "2026-11-01")
	wantTotals(t, "to the start day", q.total, totals{"training_hours": 0, "tokens_trained": 0, "examples_trained": 0})
}

// MX17: a chat that names no node counts in chats_base and chats_failed and in no per-kind figure.
// Fixture metrics-nonode: two 200 chats on a darkbloom-provider node and one 503 base chat with no node.
func TestMX17JSON(t *testing.T) {
	p, full := statsDirJSON(t, "metrics-nonode")
	wantTotals(t, "total", p.total, totals{"chats_base": 2, "chats_adapter": 1, "chats_failed": 1})
	want := kindSplit{"darkbloom-provider": {"chats_base": 1, "chats_adapter": 1, "tokens_trained": 0, "training_hours": 0}}
	checkKinds(t, "total", full.Total.ByNodeKind, want)
}

func TestMX17Table(t *testing.T) {
	r := statsDir(t, "metrics-nonode", "--format", "table")
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	var kindLines [][]string
	for _, line := range strings.Split(r.out, "\n") {
		f := strings.Fields(line)
		if len(f) > 0 && (f[0] == "darkbloom-provider" || f[0] == "uli-node") {
			kindLines = append(kindLines, f)
		}
	}
	if len(kindLines) != 1 || kindLines[0][0] != "darkbloom-provider" {
		t.Fatalf("table kind lines = %v, want only darkbloom-provider:\n%s", kindLines, r.out)
	}
	// columns after the kind: tokens_trained, training_hours, chats_base, chats_adapter
	if f := kindLines[0]; len(f) != 5 || f[3] != "1" || f[4] != "1" {
		t.Errorf("darkbloom-provider line = %v, want chats_base 1 and chats_adapter 1", f)
	}
}

func TestMX17CSV(t *testing.T) {
	r := statsDir(t, "metrics-nonode", "--format", "csv")
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q", r.code, r.errOut)
	}
	recs, err := csv.NewReader(strings.NewReader(r.out)).ReadAll()
	if err != nil || len(recs) != 3 {
		t.Fatalf("csv = %q, %v, want a header, alice and total", r.out, err)
	}
	col := map[string]int{}
	for i, h := range recs[0] {
		col[h] = i
	}
	for _, rec := range recs[1:] {
		for c, want := range map[string]float64{
			"chats_base": 2, "chats_adapter": 1, "chats_failed": 1,
			"darkbloom_provider_chats_base": 1, "darkbloom_provider_chats_adapter": 1,
			"uli_node_chats_base": 0, "uli_node_chats_adapter": 0,
		} {
			i, ok := col[c]
			if !ok {
				t.Fatalf("csv header %v lacks %s", recs[0], c)
			}
			g, err := strconv.ParseFloat(rec[i], 64)
			if err != nil || g != want {
				t.Errorf("csv row %q %s = %q, want %v", rec[0], c, rec[i], want)
			}
		}
	}
}

// MX19: the median of an even count of queue waits is the mean of the middle two, and a 404 chat counts as failed.
// Fixture metrics-edge: waits of 60 and 120 seconds, one 404 adapter chat.
func TestMX19Edge(t *testing.T) {
	p, _ := statsDirJSON(t, "metrics-edge")
	wantTotals(t, "total", p.total, totals{"median_queue_wait_seconds": 90, "chats_adapter": 1, "chats_failed": 1, "jobs_succeeded": 2})
}

// MX20 (D10): an unreadable line in a day file outside the range is skipped with a warning naming the file; inside the range it fails.
// Fixture metrics-badline: 2026-11-02 is good, 2026-11-01 holds one good job_started and one truncated line.
func TestMX20(t *testing.T) {
	t.Run("outside the range", func(t *testing.T) {
		r := statsDir(t, "metrics-badline", "--from", "2026-11-02", "--format", "json")
		if r.code != 0 {
			t.Fatalf("exit %d, stderr %q, want 0 with a warning", r.code, r.errOut)
		}
		if !strings.Contains(r.out, "total") {
			t.Errorf("stdout %q lacks the report", r.out)
		}
		if !strings.Contains(r.errOut, "2026-11-01.jsonl") {
			t.Errorf("stderr %q does not name 2026-11-01.jsonl", r.errOut)
		}
	})
	t.Run("inside the range", func(t *testing.T) {
		r := statsDir(t, "metrics-badline", "--from", "2026-11-01", "--format", "json")
		if r.code != 1 {
			t.Fatalf("exit %d, want 1, stdout %q", r.code, r.out)
		}
		if !strings.Contains(r.errOut, "2026-11-01.jsonl") || !strings.Contains(r.errOut, "2") {
			t.Errorf("stderr %q does not name the file and line 2", r.errOut)
		}
	})
}

// TestMX20LongLine: a line longer than the scanner limit follows the same
// rule as any unreadable line (design 0009 D10): skipped with a warning that
// names the file outside the range, fatal and naming the file inside it.
func TestMX20LongLine(t *testing.T) {
	dir := t.TempDir()
	in, err := os.ReadFile("testdata/metrics-badline/2026-11-02.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dir+"/2026-11-02.jsonl", in, 0o600); err != nil {
		t.Fatal(err)
	}
	good := `{"event":"job_started","time":"2026-11-01T23:00:00Z","tester":"alice","job":"j9","node":"n1","node_kind":"darkbloom-provider"}` + "\n"
	long := strings.Repeat("x", 5_000_000) + "\n"
	if err := os.WriteFile(dir+"/2026-11-01.jsonl", []byte(good+long+good), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Run("outside the range", func(t *testing.T) {
		r := runCLI(t, nil, "", "stats", "--dir", dir, "--from", "2026-11-02", "--format", "json")
		if r.code != 0 {
			t.Fatalf("exit %d, stderr %q, want 0 with a warning", r.code, r.errOut)
		}
		if !strings.Contains(r.out, "total") {
			t.Errorf("stdout %q lacks the report", r.out)
		}
		if !strings.Contains(r.errOut, "2026-11-01.jsonl") {
			t.Errorf("stderr %q does not name 2026-11-01.jsonl", r.errOut)
		}
	})
	t.Run("inside the range", func(t *testing.T) {
		r := runCLI(t, nil, "", "stats", "--dir", dir, "--from", "2026-11-01", "--format", "json")
		if r.code != 1 {
			t.Fatalf("exit %d, want 1, stdout %q", r.code, r.out)
		}
		if !strings.Contains(r.errOut, "2026-11-01.jsonl") {
			t.Errorf("stderr %q does not name 2026-11-01.jsonl", r.errOut)
		}
	})
}

// TestMX20LongLineNeighbours: the lines on both sides of an unreadable line in
// an out-of-range day file are still read (design 0009 D10), so a job started
// before or after the long line is still found when its end is in range.
func TestMX20LongLineNeighbours(t *testing.T) {
	dir := t.TempDir()
	startA := `{"event":"job_started","time":"2026-11-01T23:00:00Z","tester":"alice","job":"ja","node":"n1","node_kind":"darkbloom-provider"}` + "\n"
	startB := `{"event":"job_started","time":"2026-11-01T23:30:00Z","tester":"bob","job":"jb","node":"n1","node_kind":"darkbloom-provider"}` + "\n"
	long := strings.Repeat("x", 5_000_000) + "\n"
	if err := os.WriteFile(dir+"/2026-11-01.jsonl", []byte(startA+long+startB), 0o600); err != nil {
		t.Fatal(err)
	}
	endA := `{"event":"job_ended","time":"2026-11-02T01:00:00Z","tester":"alice","job":"ja","outcome":"succeeded","updates":4,"examples":10,"tokens":1000,"epochs":1,"error_code":""}` + "\n"
	endB := `{"event":"job_ended","time":"2026-11-02T02:30:00Z","tester":"bob","job":"jb","outcome":"succeeded","updates":6,"examples":20,"tokens":2000,"epochs":1,"error_code":""}` + "\n"
	if err := os.WriteFile(dir+"/2026-11-02.jsonl", []byte(endA+endB), 0o600); err != nil {
		t.Fatal(err)
	}
	r := runCLI(t, nil, "", "stats", "--dir", dir, "--from", "2026-11-02", "--format", "json")
	if r.code != 0 {
		t.Fatalf("exit %d, stderr %q, want 0 with a warning", r.code, r.errOut)
	}
	if !strings.Contains(r.errOut, "2026-11-01.jsonl") {
		t.Errorf("stderr %q does not name 2026-11-01.jsonl", r.errOut)
	}
	var raw struct {
		Total struct {
			TrainingHours float64   `json:"training_hours"`
			ByNodeKind    kindSplit `json:"by_node_kind"`
		} `json:"total"`
	}
	if err := json.Unmarshal([]byte(r.out), &raw); err != nil {
		t.Fatalf("stdout is not the JSON report: %v\n%s", err, r.out)
	}
	// ja ran 2h (23:00 to 01:00), jb ran 3h (23:30 to 02:30).
	if raw.Total.TrainingHours != 5 {
		t.Errorf("total training_hours = %v, want 5", raw.Total.TrainingHours)
	}
	checkKinds(t, "total", raw.Total.ByNodeKind, kindSplit{
		"darkbloom-provider": {"tokens_trained": 3000, "training_hours": 5, "chats_base": 0, "chats_adapter": 0},
	})
}
