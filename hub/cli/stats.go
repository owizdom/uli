package cli

import (
	"bufio"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"
)

// metricEvent is one line of the hub's metrics files (design 0009). It carries counts and timings only.
type metricEvent struct {
	Event            string    `json:"event"`
	Time             time.Time `json:"time"`
	Tester           string    `json:"tester"`
	Job              string    `json:"job"`
	Outcome          string    `json:"outcome"`
	Examples         int64     `json:"examples"`
	Tokens           int64     `json:"tokens"`
	Side             string    `json:"side"`
	Correct          int       `json:"correct"`
	Total            int       `json:"total"`
	ModelKind        string    `json:"model_kind"`
	NodeKind         string    `json:"node_kind"`
	Node             string    `json:"node"`
	Status           int       `json:"status"`
	PromptTokens     *int64    `json:"prompt_tokens"`
	CompletionTokens *int64    `json:"completion_tokens"`
	TTFB             float64   `json:"ttfb_ms"`
	day              string
}

type evalEntry struct {
	Job            string `json:"job"`
	AdapterCorrect *int   `json:"adapter_correct"`
	AdapterTotal   *int   `json:"adapter_total"`
	BaseCorrect    *int   `json:"base_correct"`
	BaseTotal      *int   `json:"base_total"`
}

// statRow is the report for one tester, the day or everyone.
type statRow struct {
	Tester          *string              `json:"tester,omitempty"`
	ActiveTesters   int                  `json:"active_testers"`
	JobsCreated     int                  `json:"jobs_created"`
	JobsSucceeded   int                  `json:"jobs_succeeded"`
	JobsFailed      int                  `json:"jobs_failed"`
	JobsCancelled   int                  `json:"jobs_cancelled"`
	Examples        int64                `json:"examples_trained"`
	TokensTrained   int64                `json:"tokens_trained"`
	TrainingHours   float64              `json:"training_hours"`
	MedianQueueWait float64              `json:"median_queue_wait_seconds"`
	ChatsBase       int                  `json:"chats_base"`
	ChatsAdapter    int                  `json:"chats_adapter"`
	ChatsFailed     int                  `json:"chats_failed"`
	PromptTokens    int64                `json:"prompt_tokens"`
	CompletionToks  int64                `json:"completion_tokens"`
	TokensUnknown   int                  `json:"chats_tokens_unknown"`
	TTFBp50         float64              `json:"ttfb_p50_ms"`
	TTFBp95         float64              `json:"ttfb_p95_ms"`
	ByNodeKind      map[string]*kindStat `json:"by_node_kind"`
	Evals           []evalEntry          `json:"evals"`
	AdapterAccuracy *float64             `json:"adapter_accuracy"`
	BaseAccuracy    *float64             `json:"base_accuracy"`
}

// kindStat is the part of a report that depends on the node kind (design 0009, D8).
type kindStat struct {
	TokensTrained int64   `json:"tokens_trained"`
	TrainingHours float64 `json:"training_hours"`
	ChatsBase     int     `json:"chats_base"`
	ChatsAdapter  int     `json:"chats_adapter"`
}

// kindOrder lists darkbloom-provider first, then uli-node, then any other kind by name.
func kindOrder(m map[string]*kindStat) []string {
	var ks []string
	for k := range m {
		ks = append(ks, k)
	}
	rank := func(k string) int {
		switch k {
		case "darkbloom-provider":
			return 0
		case "uli-node":
			return 1
		}
		return 2
	}
	sort.Slice(ks, func(a, b int) bool {
		if ra, rb := rank(ks[a]), rank(ks[b]); ra != rb {
			return ra < rb
		}
		return ks[a] < ks[b]
	})
	return ks
}

func eventKind(e metricEvent) string {
	if e.NodeKind == "" {
		return "uli-node"
	}
	return e.NodeKind
}

type statDay struct {
	Date  string  `json:"date"`
	Total statRow `json:"total"`
}

type statReport struct {
	From    string    `json:"from"`
	To      string    `json:"to"`
	Testers []statRow `json:"testers"`
	Total   statRow   `json:"total"`
	Daily   []statDay `json:"daily,omitempty"`
}

func cmdStats(env Env, args []string) error {
	fs := flag.NewFlagSet("stats", flag.ContinueOnError)
	dir := fs.String("dir", "", "hub store directory (default ~/.uli/hub)")
	from := fs.String("from", "", "first UTC day, YYYY-MM-DD")
	to := fs.String("to", "", "last UTC day, YYYY-MM-DD")
	format := fs.String("format", "table", "table, json or csv")
	daily := fs.Bool("daily", false, "add a per-day breakdown")
	pos, err := parseFlags(fs, args)
	if err != nil {
		return err
	}
	if len(pos) > 0 {
		return usageError{"stats takes no arguments"}
	}
	if *format != "table" && *format != "json" && *format != "csv" {
		return usageError{"--format must be table, json or csv"}
	}
	for _, d := range []string{*from, *to} {
		if d == "" {
			continue
		}
		if _, err := time.Parse("2006-01-02", d); err != nil {
			return usageError{fmt.Sprintf("%q is not a date, want YYYY-MM-DD", d)}
		}
	}
	if *dir == "" {
		home := env.Getenv("HOME")
		if home == "" {
			return usageError{"no --dir and no HOME"}
		}
		*dir = filepath.Join(home, ".uli", "hub")
	}
	if st, err := os.Stat(filepath.Join(*dir, "metrics")); err == nil && st.IsDir() {
		*dir = filepath.Join(*dir, "metrics")
	}
	files, err := filepath.Glob(filepath.Join(*dir, "*.jsonl"))
	if err != nil {
		return err
	}
	if st, err := os.Stat(*dir); err != nil || !st.IsDir() {
		return fmt.Errorf("no metrics directory at %s", *dir)
	}
	sort.Strings(files)
	var days []string
	for _, f := range files {
		d := strings.TrimSuffix(filepath.Base(f), ".jsonl")
		if _, err := time.Parse("2006-01-02", d); err == nil {
			days = append(days, d)
		}
	}
	rep := statReport{From: *from, To: *to, Testers: []statRow{}}
	if len(days) > 0 {
		if rep.From == "" {
			rep.From = days[0]
		}
		if rep.To == "" {
			rep.To = days[len(days)-1]
		}
	}
	var evs []metricEvent
	starts := map[string]jobStart{} // job_started from any day file, the first one wins
	for _, d := range days {
		outside := d < rep.From || d > rep.To
		all, skipped, err := readMetricsFile(filepath.Join(*dir, d+".jsonl"), d, outside)
		if err != nil {
			return err
		}
		if skipped > 0 {
			fmt.Fprintf(env.Stderr, "uli: warning: %s.jsonl is outside the range, skipped %d unreadable line(s)\n", d, skipped)
		}
		for _, e := range all {
			if _, ok := starts[e.Job]; ok || e.Event != "job_started" {
				continue
			}
			starts[e.Job] = jobStart{at: e.Time, kind: eventKind(e)}
		}
		if outside {
			continue
		}
		evs = append(evs, all...)
	}

	byTester := map[string][]metricEvent{}
	byDay := map[string][]metricEvent{}
	for _, e := range evs {
		byTester[e.Tester] = append(byTester[e.Tester], e)
		byDay[e.day] = append(byDay[e.day], e)
	}
	names := make([]string, 0, len(byTester))
	for n := range byTester {
		names = append(names, n)
	}
	sort.Slice(names, func(a, b int) bool { // named testers first, the operator last
		if (names[a] == "") != (names[b] == "") {
			return names[b] == ""
		}
		return names[a] < names[b]
	})
	for _, n := range names {
		r := summarize(byTester[n], starts)
		name := n
		r.Tester = &name
		rep.Testers = append(rep.Testers, r)
	}
	rep.Total = summarize(evs, starts)
	if *daily {
		for _, d := range days {
			if d < rep.From || d > rep.To {
				continue
			}
			rep.Daily = append(rep.Daily, statDay{Date: d, Total: summarize(byDay[d], starts)})
		}
	}
	switch *format {
	case "json":
		enc := json.NewEncoder(env.Stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(rep)
	case "csv":
		return writeStatsCSV(env.Stdout, rep)
	}
	writeStatsTable(env.Stdout, rep)
	return nil
}

// readMetricsFile parses one day file. With lenient set (a day outside the report
// range) an unreadable line is skipped and counted; otherwise it is an error.
func readMetricsFile(path, day string, lenient bool) ([]metricEvent, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	var out []metricEvent
	skipped := 0
	const maxLine = 1 << 22
	rd := bufio.NewReaderSize(f, 1<<16)
	for n := 1; ; n++ {
		var buf []byte
		tooLong := false
		var rerr error
		for {
			chunk, err := rd.ReadSlice('\n')
			if !tooLong {
				buf = append(buf, chunk...)
				if len(buf) > maxLine {
					tooLong = true
					buf = nil
				}
			}
			if err == bufio.ErrBufferFull {
				continue
			}
			rerr = err
			break
		}
		if rerr != nil && rerr != io.EOF {
			return nil, 0, fmt.Errorf("%s: %v", filepath.Base(path), rerr)
		}
		if rerr == io.EOF && len(buf) == 0 && !tooLong {
			return out, skipped, nil
		}
		if tooLong {
			if lenient {
				skipped++
			} else {
				return nil, 0, fmt.Errorf("%s line %d: line longer than 4 MiB", filepath.Base(path), n)
			}
		} else if line := strings.TrimSpace(string(buf)); line != "" {
			var e metricEvent
			if err := json.Unmarshal([]byte(line), &e); err != nil {
				if lenient {
					skipped++
				} else {
					return nil, 0, fmt.Errorf("%s line %d: %v", filepath.Base(path), n, err)
				}
			} else {
				e.day = day
				out = append(out, e)
			}
		}
		if rerr == io.EOF {
			return out, skipped, nil
		}
	}
}

// jobStart is a job's first job_started event, found in any day file.
type jobStart struct {
	at   time.Time
	kind string
}

func summarize(evs []metricEvent, starts map[string]jobStart) statRow {
	r := statRow{Evals: []evalEntry{}, ByNodeKind: map[string]*kindStat{}}
	kind := func(k string) *kindStat {
		if r.ByNodeKind[k] == nil {
			r.ByNodeKind[k] = &kindStat{}
		}
		return r.ByNodeKind[k]
	}
	named := map[string]bool{}
	created, started, ended := map[string]time.Time{}, map[string]time.Time{}, map[string]time.Time{}
	type sideKey struct{ job, side string }
	latest := map[sideKey]metricEvent{}
	endKind := map[string]string{}
	var ttfb []float64
	for _, e := range evs {
		if e.Tester != "" {
			named[e.Tester] = true
		}
		switch e.Event {
		case "job_created":
			r.JobsCreated++
			created[e.Job] = e.Time
		case "job_started":
			if _, ok := started[e.Job]; !ok {
				started[e.Job] = e.Time
			}
		case "job_ended":
			switch e.Outcome {
			case "succeeded":
				r.JobsSucceeded++
			case "failed":
				r.JobsFailed++
			case "cancelled":
				r.JobsCancelled++
			}
			r.Examples += e.Examples
			r.TokensTrained += e.Tokens
			ended[e.Job] = e.Time
			k := eventKind(e)
			if st, ok := starts[e.Job]; ok {
				k = st.kind
			}
			kind(k).TokensTrained += e.Tokens
			endKind[e.Job] = k
		case "eval_recorded":
			k := sideKey{e.Job, e.Side}
			if old, ok := latest[k]; !ok || !e.Time.Before(old.Time) {
				latest[k] = e
			}
		case "chat":
			hasNode := e.Node != "" // a refused request names no node and belongs to no kind
			if e.ModelKind == "adapter" {
				r.ChatsAdapter++
				if hasNode {
					kind(eventKind(e)).ChatsAdapter++
				}
			} else {
				r.ChatsBase++
				if hasNode {
					kind(eventKind(e)).ChatsBase++
				}
			}
			if e.Status >= 400 {
				r.ChatsFailed++
				continue
			}
			ttfb = append(ttfb, e.TTFB)
			if e.PromptTokens == nil || e.CompletionTokens == nil {
				r.TokensUnknown++
			}
			if e.PromptTokens != nil {
				r.PromptTokens += *e.PromptTokens
			}
			if e.CompletionTokens != nil {
				r.CompletionToks += *e.CompletionTokens
			}
		}
	}
	r.ActiveTesters = len(named)
	var waits []float64
	for job, s := range started {
		if c, ok := created[job]; ok {
			waits = append(waits, s.Sub(c).Seconds())
		}
	}
	for job, e := range ended {
		if st, ok := starts[job]; ok {
			r.TrainingHours += e.Sub(st.at).Hours()
			kind(endKind[job]).TrainingHours += e.Sub(st.at).Hours()
		}
	}
	r.MedianQueueWait = median(waits)
	r.TTFBp50, r.TTFBp95 = nearestRank(ttfb, 0.5), nearestRank(ttfb, 0.95)

	jobs := map[string]*evalEntry{}
	for k, e := range latest {
		ent := jobs[k.job]
		if ent == nil {
			ent = &evalEntry{Job: k.job}
			jobs[k.job] = ent
		}
		c, t := e.Correct, e.Total
		if k.side == "adapter" {
			ent.AdapterCorrect, ent.AdapterTotal = &c, &t
		} else {
			ent.BaseCorrect, ent.BaseTotal = &c, &t
		}
	}
	var ids []string
	for id := range jobs {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	var ac, at, bc, bt int
	for _, id := range ids {
		ent := jobs[id]
		r.Evals = append(r.Evals, *ent)
		if ent.AdapterTotal != nil && ent.BaseTotal != nil {
			ac, at = ac+*ent.AdapterCorrect, at+*ent.AdapterTotal
			bc, bt = bc+*ent.BaseCorrect, bt+*ent.BaseTotal
		}
	}
	if at > 0 && bt > 0 {
		a, b := float64(ac)/float64(at), float64(bc)/float64(bt)
		r.AdapterAccuracy, r.BaseAccuracy = &a, &b
	}
	return r
}

func median(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	sort.Float64s(xs)
	if n := len(xs); n%2 == 0 {
		return (xs[n/2-1] + xs[n/2]) / 2
	}
	return xs[len(xs)/2]
}

// nearestRank returns the ceil(q*n)-th smallest value, 0 for none.
func nearestRank(xs []float64, q float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	sort.Float64s(xs)
	i := int(math.Ceil(q*float64(len(xs)))) - 1
	return xs[max(i, 0)]
}

func statNum(f float64) string { return strconv.FormatFloat(f, 'f', -1, 64) }

func optNum(f *float64, null string) string {
	if f == nil {
		return null
	}
	return statNum(*f)
}

func rowName(r statRow) string {
	switch {
	case r.Tester == nil:
		return "total"
	case *r.Tester == "":
		return "(operator)"
	}
	return *r.Tester
}

var statCols = []string{"active_testers", "jobs_created", "jobs_succeeded", "jobs_failed", "jobs_cancelled", "examples_trained",
	"tokens_trained", "training_hours", "median_queue_wait_seconds", "chats_base", "chats_adapter", "chats_failed",
	"prompt_tokens", "completion_tokens", "chats_tokens_unknown", "ttfb_p50_ms", "ttfb_p95_ms", "adapter_accuracy", "base_accuracy"}

func (r statRow) cells(null string) []string {
	return []string{
		strconv.Itoa(r.ActiveTesters), strconv.Itoa(r.JobsCreated), strconv.Itoa(r.JobsSucceeded), strconv.Itoa(r.JobsFailed),
		strconv.Itoa(r.JobsCancelled), strconv.FormatInt(r.Examples, 10), strconv.FormatInt(r.TokensTrained, 10),
		statNum(r.TrainingHours), statNum(r.MedianQueueWait), strconv.Itoa(r.ChatsBase), strconv.Itoa(r.ChatsAdapter),
		strconv.Itoa(r.ChatsFailed), strconv.FormatInt(r.PromptTokens, 10), strconv.FormatInt(r.CompletionToks, 10),
		strconv.Itoa(r.TokensUnknown), statNum(r.TTFBp50), statNum(r.TTFBp95), optNum(r.AdapterAccuracy, null), optNum(r.BaseAccuracy, null),
	}
}

var kindCSVOrder = []string{"darkbloom-provider", "uli-node"}

func kindCSVCols() []string {
	var out []string
	for _, k := range kindCSVOrder {
		p := strings.ReplaceAll(k, "-", "_") + "_"
		out = append(out, p+"tokens_trained", p+"training_hours", p+"chats_base", p+"chats_adapter")
	}
	return out
}

// kindCells fills the per-kind columns, 0 for a kind with no events.
func (r statRow) kindCells() []string {
	var out []string
	for _, k := range kindCSVOrder {
		v := r.ByNodeKind[k]
		if v == nil {
			v = &kindStat{}
		}
		out = append(out, strconv.FormatInt(v.TokensTrained, 10), statNum(v.TrainingHours), strconv.Itoa(v.ChatsBase), strconv.Itoa(v.ChatsAdapter))
	}
	return out
}

func writeStatsCSV(w io.Writer, rep statReport) error {
	cw := csv.NewWriter(w)
	_ = cw.Write(append(append(append([]string{"tester"}, statCols...), "date"), kindCSVCols()...))
	for _, r := range append(append([]statRow{}, rep.Testers...), rep.Total) {
		name := "total"
		if r.Tester != nil {
			name = *r.Tester
		}
		_ = cw.Write(append(append(append([]string{name}, r.cells("")...), ""), r.kindCells()...))
	}
	for _, d := range rep.Daily {
		_ = cw.Write(append(append(append([]string{"total"}, d.Total.cells("")...), d.Date), d.Total.kindCells()...))
	}
	cw.Flush()
	return cw.Error()
}

func writeStatsTable(w io.Writer, rep statReport) {
	fmt.Fprintf(w, "usage from %s to %s (UTC days)\n\n", rep.From, rep.To)
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, strings.Join(append([]string{"tester"}, statCols...), "\t"))
	for _, r := range append(append([]statRow{}, rep.Testers...), rep.Total) {
		fmt.Fprintln(tw, strings.Join(append([]string{rowName(r)}, r.cells("-")...), "\t"))
	}
	if len(rep.Daily) > 0 {
		fmt.Fprintln(tw)
		for _, d := range rep.Daily {
			fmt.Fprintln(tw, strings.Join(append([]string{d.Date}, d.Total.cells("-")...), "\t"))
		}
	}
	_ = tw.Flush()
	if len(rep.Total.ByNodeKind) > 0 {
		fmt.Fprintln(w)
		kw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
		fmt.Fprintln(kw, "node kind\ttokens_trained\ttraining_hours\tchats_base\tchats_adapter")
		for _, k := range kindOrder(rep.Total.ByNodeKind) {
			v := rep.Total.ByNodeKind[k]
			fmt.Fprintf(kw, "%s\t%d\t%s\t%d\t%d\n", k, v.TokensTrained, statNum(v.TrainingHours), v.ChatsBase, v.ChatsAdapter)
		}
		_ = kw.Flush()
	}
}
