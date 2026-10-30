package cli

import (
	"fmt"
	"math"
	"strings"
	"time"
	"unicode/utf8"

	"uli/hub/jobs"
	"uli/hub/routing"
)

const (
	labelWidth   = 11
	headerWidth  = 54
	watchCells   = 30
	statusCells  = 10
	columnGutter = 3
	sparkCells   = 12
)

var sparkRunes = []rune("▁▂▃▄▅▆▇█")

// RenderWatch renders one job, and the node holding it when known, for `uli watch`.
func RenderWatch(j jobs.Job, n *routing.Node, now time.Time) string {
	var b strings.Builder
	switch j.State {
	case jobs.Succeeded:
		writeSucceeded(&b, j)
	case jobs.Failed, jobs.Cancelled:
		writeEnded(&b, j)
	default:
		writeRunning(&b, j, n, now)
	}
	return b.String()
}

func line(b *strings.Builder, label, text string) {
	fmt.Fprintf(b, "  %s%s\n", padRight(label, labelWidth), text)
}

func writeRunning(b *strings.Builder, j jobs.Job, n *routing.Node, now time.Time) {
	summary := fmt.Sprintf("%s · %s · rank %d · %d epochs", j.Name, j.Base, j.Config.Rank, j.Config.Epochs)
	fmt.Fprintf(b, "  %s%s\n\n", padRight(summary, headerWidth), j.State)

	p := j.Progress
	line(b, "progress", fmt.Sprintf("%s   %.0f%%   update %s / %s",
		bar(p.Percent, watchCells), p.Percent, thousands(p.Updates), thousands(j.Totals.Updates)))
	epoch := p.Epoch
	if epoch < 1 {
		epoch = 1
	}
	line(b, "epoch", fmt.Sprintf("%d of %d", epoch, j.Config.Epochs))
	if len(j.Losses) > 0 {
		line(b, "loss", fmt.Sprintf("%.2f %s %.2f", j.Losses[0], sparkline(j.Losses), j.Losses[len(j.Losses)-1]))
	}
	timing := padRight(clock(time.Duration(p.ElapsedSeconds*float64(time.Second))), 14)
	if p.ETASeconds != nil {
		timing += "eta  " + eta(time.Duration(*p.ETASeconds*float64(time.Second)))
	} else {
		timing = strings.TrimRight(timing, " ")
	}
	line(b, "elapsed", timing)
	if c := j.Checkpoint; c != nil {
		line(b, "checkpoint", fmt.Sprintf("update %d · %s", c.Updates, ago(now.Sub(c.At))))
	}
	if j.State == jobs.Queued {
		line(b, "waiting", "for a node holding "+j.Base)
	}
	if n != nil {
		l := n.Beat.Load
		b.WriteString("\n")
		line(b, "node", fmt.Sprintf("%s · serving %.1f req/s alongside training", n.Beat.Node, l.RequestsPerMinute/60))
		line(b, "gaps", fmt.Sprintf("%.0f%% idle → training · longest piece %.2f s", l.TrainingShare*100, l.LongestPieceSeconds))
	}
	fmt.Fprintf(b, "\n  ctrl-c leaves the job running · uli cancel %s stops it\n", j.Name)
}

func writeSucceeded(b *strings.Builder, j jobs.Job) {
	fmt.Fprintf(b, "  ✓ %s succeeded in %s\n\n", j.Name, clock(ranFor(j)))
	model := adapterModel(j)
	size := ""
	if j.Adapter != nil {
		size = " · " + byteSize(j.Adapter.Bytes)
	}
	line(b, "adapter", model+size+" · stored on hub")
	if e := j.Eval.Adapter; e != nil && e.Total > 0 {
		text := fmt.Sprintf("%.1f%% exact match", pct(e.Correct, e.Total))
		if o := j.Eval.Base; o != nil && o.Total > 0 {
			text += fmt.Sprintf("   (base with every label: %.1f%%)", pct(o.Correct, o.Total))
		}
		line(b, "held-out", text)
	}
	if j.DataDeleted {
		line(b, "data", "training files deleted from the node")
	}
	b.WriteString("\n")
	line(b, "try it", "uli chat "+model)
	line(b, "api", fmt.Sprintf("model %q at /v1/chat/completions", model))
}

func writeEnded(b *strings.Builder, j jobs.Job) {
	fmt.Fprintf(b, "  ✗ %s %s after %s\n", j.Name, j.State, clock(ranFor(j)))
	if j.Error != "" {
		b.WriteString("\n")
		line(b, "error", j.Error)
	}
	if j.DataDeleted {
		b.WriteString("\n")
		line(b, "data", "training files deleted from the node")
	}
}

// RenderStatus renders every job and node for `uli status`.
func RenderStatus(js []jobs.Job, ns []routing.Node, now time.Time) string {
	var b strings.Builder
	if len(js) == 0 {
		b.WriteString("  no jobs\n")
	} else {
		rows := [][]string{{"JOB", "BASE", "STATE", "PROGRESS", "ADAPTER"}}
		for _, j := range js {
			rows = append(rows, []string{j.Name, j.Base, string(j.State), statusProgress(j), statusAdapter(j)})
		}
		table(&b, rows)
	}
	if len(ns) > 0 {
		b.WriteString("\n")
		rows := [][]string{{"NODE", "BASE", "ADAPTERS CACHED", "LOAD"}}
		for _, n := range ns {
			bt := n.Beat
			rows = append(rows, []string{bt.Node, bt.Base,
				fmt.Sprintf("%d of %d", len(bt.Adapters.Resident), bt.Adapters.MaxResident),
				fmt.Sprintf("%.1f req/s · %.0f%% idle → training", bt.Load.RequestsPerMinute/60, bt.Load.TrainingShare*100)})
		}
		table(&b, rows)
	}
	return b.String()
}

func statusProgress(j jobs.Job) string {
	if j.State == jobs.Cancelled || j.State == jobs.Failed {
		return "─"
	}
	return fmt.Sprintf("%s %4s", bar(j.Progress.Percent, statusCells), fmt.Sprintf("%.0f%%", j.Progress.Percent))
}

func statusAdapter(j jobs.Job) string {
	switch {
	case j.State == jobs.Succeeded:
		return adapterModel(j)
	case j.State == jobs.Training && j.Progress.ETASeconds != nil:
		return "eta " + eta(time.Duration(*j.Progress.ETASeconds*float64(time.Second)))
	case j.DataDeleted:
		return "data deleted"
	}
	return ""
}

// table writes rows with each column padded to its widest cell plus the gutter; the last column is not padded.
func table(b *strings.Builder, rows [][]string) {
	widths := make([]int, len(rows[0]))
	for _, r := range rows {
		for i, c := range r {
			widths[i] = max(widths[i], utf8.RuneCountInString(c))
		}
	}
	for _, r := range rows {
		var l strings.Builder
		for i, c := range r {
			if i == len(r)-1 {
				l.WriteString(c)
			} else {
				l.WriteString(padRight(c, widths[i]+columnGutter))
			}
		}
		b.WriteString("  " + strings.TrimRight(l.String(), " ") + "\n")
	}
}

func adapterModel(j jobs.Job) string {
	if j.Adapter != nil && j.Adapter.Model != "" {
		return j.Adapter.Model
	}
	return j.Base + ":" + j.Name
}

func ranFor(j jobs.Job) time.Duration {
	if j.StartedAt == nil || j.EndedAt == nil {
		return 0
	}
	return j.EndedAt.Sub(*j.StartedAt)
}

func padRight(s string, width int) string {
	if n := utf8.RuneCountInString(s); n < width {
		return s + strings.Repeat(" ", width-n)
	}
	return s
}

// bar draws percent as filled cells of █ over ░.
func bar(percent float64, cells int) string {
	f := int(math.Floor(percent * float64(cells) / 100))
	f = min(max(f, 0), cells)
	return strings.Repeat("█", f) + strings.Repeat("░", cells-f)
}

// sparkline draws the losses as bucket means scaled between the smallest and largest mean.
func sparkline(losses []float64) string {
	k := min(sparkCells, len(losses))
	means := make([]float64, k)
	lo, hi := math.Inf(1), math.Inf(-1)
	for i := range means {
		part := losses[i*len(losses)/k : (i+1)*len(losses)/k]
		sum := 0.0
		for _, v := range part {
			sum += v
		}
		means[i] = sum / float64(len(part))
		lo, hi = math.Min(lo, means[i]), math.Max(hi, means[i])
	}
	var s []rune
	for _, m := range means {
		level := 0
		if hi > lo {
			level = int(math.Round((m - lo) / (hi - lo) * float64(len(sparkRunes)-1)))
		}
		s = append(s, sparkRunes[level])
	}
	return string(s)
}

// clock prints a duration as "7h 08m".
func clock(d time.Duration) string {
	m := int(math.Round(d.Minutes()))
	return fmt.Sprintf("%dh %02dm", m/60, m%60)
}

// eta prints a remaining time as "~4h 10m", dropping zero minutes.
func eta(d time.Duration) string {
	m := int(math.Round(d.Minutes()))
	if m%60 == 0 {
		return fmt.Sprintf("~%dh", m/60)
	}
	return fmt.Sprintf("~%dh %02dm", m/60, m%60)
}

func ago(d time.Duration) string {
	m := int(d.Minutes())
	switch {
	case m < 1:
		return "just now"
	case m < 60:
		return fmt.Sprintf("%d min ago", m)
	}
	return clock(d) + " ago"
}

func thousands(n int) string {
	s := fmt.Sprint(n)
	for i := len(s) - 3; i > 0; i -= 3 {
		s = s[:i] + "," + s[i:]
	}
	return s
}

func pct(correct, total int) float64 { return 100 * float64(correct) / float64(total) }

// byteSize prints a size as B, KB or MB, rounded to whole units.
func byteSize(n int64) string {
	switch {
	case n < 1<<10:
		return fmt.Sprintf("%d B", n)
	case n < 1<<20:
		return fmt.Sprintf("%d KB", int64(math.Round(float64(n)/(1<<10))))
	}
	return fmt.Sprintf("%d MB", int64(math.Round(float64(n)/(1<<20))))
}
