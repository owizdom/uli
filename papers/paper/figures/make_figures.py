"""Draws the paper's data figures from the evidence bundles. Run from anywhere:
python3 papers/paper/figures/make_figures.py   (needs matplotlib and numpy)
Every figure reads a file under docs/reports/evidence/; nothing is smoothed or invented."""

import gzip
import json
import os

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.normpath(os.path.join(HERE, "..", "..", "..", "docs", "reports", "evidence"))
A2 = os.path.join(EV, "2026-10-29-a2-serving-v2-warmup")
A1 = os.path.join(EV, "2026-10-29-a1-grade-v2")
M2 = os.path.join(EV, "2026-10-29-a7-a8-e2e")

RED = "#e8251b"
INK = "#1a1a1a"
GREY = "#8c8c8c"
LIGHT = "#d9d9d9"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.edgecolor": GREY,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "axes.labelcolor": "#333333",
    "legend.frameon": False,
    "pdf.fonttype": 42,
})


def events(path):
    with gzip.open(os.path.join(path, "events.jsonl.gz"), "rt") as f:
        return [json.loads(line) for line in f]


def arm_windows(ev):
    starts, out = {}, []
    for e in ev:
        if e["kind"] == "arm_start":
            starts[e["values"]["arm"]] = (e["tNanos"], e["values"]["candidate"])
        elif e["kind"] == "arm_end":
            t0, cand = starts[e["values"]["arm"]]
            out.append((e["values"]["arm"], bool(cand), t0, e["tNanos"]))
    return out


def save(fig, name):
    fig.savefig(os.path.join(HERE, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def cdf(ax, values, **kw):
    v = np.sort(np.asarray(values))
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", **kw)


ev = events(A2)
arms = arm_windows(ev)
summary = json.load(open(os.path.join(A2, "summary.json")))["results"]

# Figure: piece durations in the candidate arms, with the per-micro-step longest-piece p99 and the bound.
pieces = []
for _, cand, t0, t1 in arms:
    if cand:
        pieces += [e["values"]["ns"] / 1e9 for e in ev if e["kind"] == "piece" and t0 <= e["tNanos"] <= t1]
p99_longest = summary["candidate_longest_piece_seconds"]["p99"]
fig, ax = plt.subplots(figsize=(3.3, 2.1))
cdf(ax, pieces, color=RED, lw=1.1)
ax.axvline(p99_longest, color=INK, lw=0.7, ls=(0, (3, 2)))
ax.axvline(0.25, color=GREY, lw=0.7)
ax.text(p99_longest * 0.95, 1.05, "longest piece per micro-step, p99 0.145 s", color=INK, fontsize=7, ha="right")
ax.text(0.25 * 1.06, 0.12, "0.25 s\nbound", color=GREY, fontsize=7, ha="left")
ax.set_xscale("log")
ax.set_xlim(1e-3, 0.6)
ax.set_ylim(0, 1.12)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("training piece duration (s)")
ax.set_ylabel("fraction of pieces")
save(fig, "pieces.pdf")
print("pieces", len(pieces), "max", max(pieces))

# Figure: TTFT CDFs, baseline arms against candidate arms.
sub, first = {}, {}
for e in ev:
    if e["kind"] == "request_submitted":
        sub[e["id"]] = e["tNanos"]
    elif e["kind"] == "first_token":
        first[e["id"]] = e["tNanos"]
ttft = {True: [], False: []}
for _, cand, t0, t1 in arms:
    for rid, ts in sub.items():
        if t0 <= ts <= t1 and rid in first:
            ttft[cand].append((first[rid] - ts) / 1e9)
fig, ax = plt.subplots(figsize=(3.3, 2.1))
cdf(ax, ttft[False], color=GREY, lw=1.1, label="serving only")
cdf(ax, ttft[True], color=RED, lw=1.1, label="training in the gaps")
ax.set_xscale("log")
ax.set_xticks([1, 2, 4, 8, 12])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.minorticks_off()
ax.set_xlabel("time to first token (s)")
ax.set_ylabel("fraction of requests")
ax.set_ylim(0, 1.01)
ax.legend(loc="lower right", fontsize=7.5, handlelength=1.4)
save(fig, "ttft.pdf")
print("ttft n", len(ttft[False]), len(ttft[True]), "p50", np.median(ttft[False]), np.median(ttft[True]))

# Figure: a 60 s window of one candidate arm: requests and training micro-steps on one time axis.
arm1 = [a for a in arms if a[1]][0]
t0 = arm1[2] + 120e9
t1 = t0 + 60e9
fin = {e["id"]: e["tNanos"] for e in ev if e["kind"] == "request_finished"}
reqs = sorted((sub[i], first.get(i), fin.get(i)) for i in sub if t0 - 30e9 <= sub[i] <= t1 and fin.get(i, 0) >= t0)
ms_end = [e["tNanos"] for e in ev if e["kind"] == "micro_step_end" and t0 <= e["tNanos"] <= t1]
fig, ax = plt.subplots(figsize=(6.6, 1.75))
busy = sorted(((s, e) for s, _, e in reqs))
idle, cursor = [], t0
for s, e in busy:
    if s > cursor:
        idle.append((cursor, min(s, t1)))
    cursor = max(cursor, e)
if cursor < t1:
    idle.append((cursor, t1))
for a, b in idle:
    ax.plot([(a - t0) / 1e9, (b - t0) / 1e9], [0, 0], color="#c8c8c8", lw=2.6, solid_capstyle="butt")
for t in ms_end:
    ax.plot([(t - t0) / 1e9], [0.42], marker="v", color=RED, ms=3.6, mew=0)
lanes = []
for s, f, e in reqs:
    lane = next((i for i, end in enumerate(lanes) if end < s), None)
    if lane is None:
        lanes.append(e)
        lane = len(lanes) - 1
    else:
        lanes[lane] = e
    y = 1 + lane
    ax.plot([max(0, (s - t0) / 1e9), (e - t0) / 1e9], [y, y], color=INK, lw=2.6, solid_capstyle="butt")
    if f and f >= t0:
        ax.plot([(f - t0) / 1e9], [y], marker="|", color="white", ms=5, mew=1)
ax.set_xlim(0, 60)
ax.set_ylim(-0.8, len(lanes) + 0.6)
ax.set_yticks([0, 1])
ax.set_yticklabels(["loop idle", "requests"])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("seconds")
save(fig, "timeline.pdf")
print("timeline requests", len(reqs), "micro-step ends", len(ms_end), "idle spans", len(idle))

# Figure: accuracy, base against adapter, with n.
a1 = json.load(open(os.path.join(A1, "summary.json")))["results"]
rows = [
    ("EngineV2 node\nn = 500", a1["base_correct"] / a1["heldout_rows"] * 100, a1["adapter_correct"] / a1["heldout_rows"] * 100),
]
base_hub = adapter_hub = None
for fn, which in (("eval-base.txt", "base"), ("eval-adapter.txt", "adapter")):
    txt = open(os.path.join(M2, fn)).read()
    for line in txt.splitlines():
        if "exact match (" in line:
            k = int(line.split("exact match (")[1].split(" of ")[0])
            n = int(line.split(" of ")[1].split(")")[0])
            if which == "base":
                base_hub = (k, n)
            else:
                adapter_hub = (k, n)
rows.append((f"through the hub\nn = {base_hub[1]}", base_hub[0] / base_hub[1] * 100, adapter_hub[0] / adapter_hub[1] * 100))
fig, ax = plt.subplots(figsize=(3.3, 2.0))
y = np.arange(len(rows))[::-1]
for yi, (label, b, a) in zip(y, rows):
    ax.plot([b, a], [yi, yi], color=LIGHT, lw=1.2, zorder=1)
    ax.scatter([b], [yi], s=26, color=GREY, zorder=2)
    ax.scatter([a], [yi], s=26, color=RED, zorder=2)
    ax.text(b - 1.2, yi + 0.18, f"{b:.1f}", ha="right", fontsize=7.5, color=GREY)
    ax.text(a + 1.2, yi + 0.18, f"{a:.1f}", ha="left", fontsize=7.5, color=RED)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(0, 100)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.set_xlabel("held-out accuracy (%)")
ax.scatter([], [], s=20, color=GREY, label="base, all 77 labels in prompt")
ax.scatter([], [], s=20, color=RED, label="adapter, query only")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=2, fontsize=7, handletextpad=0.2, columnspacing=1.0)
save(fig, "accuracy.pdf")
print("accuracy rows", rows)

# Figure: the overnight run's loss per optimizer update, with the two resume points and the stall.
job = json.load(open(os.path.join(M2, "job-final.json")))
loss = np.asarray(job["losses"])
resumes = [r["fromUpdates"] for r in job["resumes"]]
stall_at = json.load(open(os.path.join(M2, "job-before-restart2.json")))["progress"]["updates"]
fig, ax = plt.subplots(figsize=(6.6, 2.0))
ax.plot(np.arange(1, len(loss) + 1), loss, color=INK, lw=0.5)
for r in resumes:
    ax.axvline(r, color=RED, lw=0.8)
ax.axvline(stall_at, color=GREY, lw=0.8, ls=(0, (3, 2)))
ax.text(resumes[0] + 12, 3.0, f"resumed from {resumes[0]}", color=RED, fontsize=7.5)
ax.text(resumes[1] - 12, 3.0, f"resumed from {resumes[1]}", color=RED, fontsize=7.5, ha="right")
ax.text(stall_at + 12, 1.4, f"stalled at {stall_at}", color=GREY, fontsize=7.5)
ax.set_yscale("log")
ax.set_xlim(0, len(loss))
ax.set_xlabel("optimizer update")
ax.set_ylabel("training loss")
save(fig, "overnight.pdf")
print("loss n", len(loss), "resumes", resumes, "stall", stall_at)
