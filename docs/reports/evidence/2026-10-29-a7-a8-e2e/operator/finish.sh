#!/bin/bash
# One command for the whole hub loop: build, start a hub and a node, train the Banking77 job through the
# uli CLI, kill the node mid-job and restart it, evaluate the adapter and the base through the hub, print the
# A7 and A8 verdicts and write an evidence bundle.
#
# Usage: demo/e2e.sh [--smoke] [--dry-run] [--skip-preconditions] [--help]
#
#   (no flag)             the overnight run: Banking77 at A1's configuration, one SIGKILL of the node, 100-row eval
#   --smoke               four short jobs (about 20 minutes) in a temporary hub and node store
#   --dry-run             print the resolved configuration and the steps, change nothing
#   --skip-preconditions  skip the AC power, clean tree and memory pressure checks (development only)
#
# Environment (defaults in brackets):
#   ULI_HOME [~/.uli]                  hub store, node store and data live below it
#   ULI_DATA_DIR [$ULI_HOME/data/banking77]   output of demo/banking77/prepare.py
#   ULI_MODEL_DIR [$ULI_HOME/models/Qwen3.5-9B-MLX-4bit-mtp]
#   ULI_A1_RUNS [<repo>/runs]          holds the A1 round 2 adapter and events
#   ULI_EVIDENCE_DIR [<repo>/docs/reports/evidence/<date>-a7-a8-e2e, or -smoke-e2e]
#   ULI_HUB_PORT [8080], ULI_NODE_PORT [8081], ULI_POLL_SECONDS [5]
#
# The script deletes only the temporary store of a --smoke run, and only a directory it created inside the
# evidence directory. Exit status 0 means every verdict passed.

set -euo pipefail

ROOT=/Users/macbook/Desktop/code/uli-wt/m2-int

SMOKE=0
DRY_RUN=0
SKIP_PRECONDITIONS=0

usage() {
    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//' >&2
}

for arg in "$@"; do
    case "$arg" in
        --smoke) SMOKE=1 ;;
        --dry-run) DRY_RUN=1 ;;
        --skip-preconditions) SKIP_PRECONDITIONS=1 ;;
        --help | -h) usage; exit 0 ;;
        *) echo "e2e: unknown argument '$arg'" >&2; usage; exit 2 ;;
    esac
done

ULI_HOME=${ULI_HOME:-$HOME/.uli}
DATA_DIR=${ULI_DATA_DIR:-$ULI_HOME/data/banking77}
MODEL_DIR=${ULI_MODEL_DIR:-$ULI_HOME/models/Qwen3.5-9B-MLX-4bit-mtp}
A1_RUNS=${ULI_A1_RUNS:-$ROOT/runs}
A1_ADAPTER=$A1_RUNS/2026-10-28-a1-learning-2ac7bfcb.adapter.safetensors
A1_EVENTS=$A1_RUNS/2026-10-28-a1-learning-2ac7bfcb/events.jsonl.gz
HUB_PORT=${ULI_HUB_PORT:-8080}
NODE_PORT=${ULI_NODE_PORT:-8081}
POLL=${ULI_POLL_SECONDS:-5}
BASE_ID=qwen3.5-9b
NODE_ID=e2e-node
DAY=$(date -u +%Y-%m-%d)
if [ "$SMOKE" -eq 1 ]; then
    EVIDENCE_DIR=${ULI_EVIDENCE_DIR:-$ROOT/docs/reports/evidence/$DAY-smoke-e2e}
else
    EVIDENCE_DIR=${ULI_EVIDENCE_DIR:-$ROOT/docs/reports/evidence/$DAY-a7-a8-e2e}
fi
HUB_URL=http://127.0.0.1:$HUB_PORT
NODE_URL=http://127.0.0.1:$NODE_PORT

# A smoke run keeps hub and node files in a directory of its own; the overnight run uses the default stores.
STATE_DIR=$EVIDENCE_DIR/.state
if [ "$SMOKE" -eq 1 ]; then
    HUB_DIR=$STATE_DIR/hub
    NODE_DIR=$STATE_DIR/node
else
    HUB_DIR=$ULI_HOME/hub
    NODE_DIR=$ULI_HOME/node
fi

ULI_BIN=$ROOT/hub/bin/uli
NODE_BIN=
LOG_DIR=$EVIDENCE_DIR
HUB_PID=
NODE_PID=
WATCH_PID=
FAILURES=0
SUBMITTED=0
BUNDLING=0

if [ "$DRY_RUN" -eq 1 ]; then
    echo "e2e dry run (nothing is built, started or written)"
    echo "mode:         $([ "$SMOKE" -eq 1 ] && echo smoke || echo overnight)"
    echo "repo:         $ROOT"
    echo "data:         $DATA_DIR"
    echo "model:        $MODEL_DIR"
    echo "A1 runs:      $A1_RUNS"
    echo "hub:          $HUB_URL  store $HUB_DIR"
    echo "node:         $NODE_URL  store $NODE_DIR"
    echo "evidence:     $EVIDENCE_DIR"
    echo "steps:        preconditions, build, to_chat, hub, node, $([ "$SMOKE" -eq 1 ] && echo 'S1 to S4 and the A10 live check' || echo 'submit, A7 kill and restart, watch, A8 evals, A10 live check, A1 adapter comparison'), evidence bundle"
    exit 0
fi

# ---------------------------------------------------------------- logging and cleanup

log() {
    local line
    line="$(date -u +%H:%M:%S) $*"
    echo "$line"
    if [ -d "$LOG_DIR" ]; then echo "$line" >> "$LOG_DIR/e2e.log"; fi
}

# die MESSAGE: once a job was submitted, a failure still writes the metadata and manifest before it exits.
die() {
    echo "e2e: $*" >&2
    if [ "$SUBMITTED" -eq 1 ] && [ "$BUNDLING" -eq 0 ]; then
        FAILURES=$((FAILURES + 1))
        log "e2e: aborted: $*"
        write_bundle || true
    fi
    exit 1
}

stop_pid() {
    local pid=$1
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then return 0; fi
    kill "$pid" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 "$pid" 2>/dev/null || return 0
        sleep 1
    done
    kill -9 "$pid" 2>/dev/null || true
}

# shellcheck disable=SC2329  # runs through the EXIT trap
cleanup() {
    local status=$?
    trap - EXIT
    stop_pid "$WATCH_PID"
    stop_pid "$NODE_PID"
    stop_pid "$HUB_PID"
    # Only the temporary store this run created is removed, and only when it sits inside its evidence directory.
    if [ "$SMOKE" -eq 1 ] && [ -d "$STATE_DIR" ] && [ "$(basename "$STATE_DIR")" = ".state" ] \
        && [ "$(dirname "$STATE_DIR")" = "$EVIDENCE_DIR" ]; then
        rm -rf "$STATE_DIR"
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# ---------------------------------------------------------------- preconditions

check_tools() {
    local t
    for t in swift go jq curl python3 shasum git pmset sysctl grep; do
        command -v "$t" > /dev/null || die "missing tool: $t"
    done
}

check_files() {
    [ -d "$MODEL_DIR" ] || die "no model directory at $MODEL_DIR"
    [ -f "$DATA_DIR/train.jsonl" ] && [ -f "$DATA_DIR/heldout.jsonl" ] && [ -f "$DATA_DIR/labels.json" ] \
        || die "no Banking77 data in $DATA_DIR; run python3 -I demo/banking77/prepare.py"
    [ -f "$ROOT/vendor/mlx.metallib" ] || die "$ROOT/vendor/mlx.metallib is missing; run scripts/bootstrap.sh"
    if [ "$SMOKE" -eq 1 ]; then
        [ -f "$A1_EVENTS" ] || die "A1 round 2 events missing: $A1_EVENTS (set ULI_A1_RUNS)"
    else
        [ -f "$A1_ADAPTER" ] || die "A1 round 2 adapter missing: $A1_ADAPTER (set ULI_A1_RUNS)"
    fi
}

check_ports() {
    local p
    for p in "$HUB_PORT" "$NODE_PORT"; do
        if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$p/"; then die "port $p is already in use"; fi
    done
}

# A queued or training job left in the default hub store would make the new job wait behind it.
check_hub_store() {
    local rec state
    [ "$SMOKE" -eq 0 ] || return 0
    for rec in "$HUB_DIR"/jobs/*/job.json; do
        [ -f "$rec" ] || continue
        state=$(jq -r .state "$rec" 2> /dev/null || echo unreadable)
        case "$state" in
            queued | training)
                die "hub store $HUB_DIR holds a $state job ($(basename "$(dirname "$rec")")) from an earlier run; stop any hub or node, then move $HUB_DIR aside (mv $HUB_DIR $HUB_DIR.old) or set ULI_HOME to another directory"
                ;;
        esac
    done
}

check_pressure() {
    local level
    level=$(sysctl -n kern.memorystatus_vm_pressure_level 2> /dev/null || echo 0)
    [ "$level" = "1" ] || die "memory pressure level is $level, not normal (1); close other apps"
}

check_measurement_conditions() {
    pmset -g batt | head -1 | grep -q "AC Power" || die "not on AC power"
    [ -z "$(git -C "$ROOT" status --porcelain)" ] || die "git tree is not clean"
    check_pressure
}


# ---------------------------------------------------------------- build and data

NODE_BIN=$ROOT/node/.build/arm64-apple-macosx/release

TRAIN=$DATA_DIR/train.chat.jsonl
HELDOUT=$DATA_DIR/heldout.chat.jsonl
BASE_SYSTEM=$DATA_DIR/base-system.txt

# ---------------------------------------------------------------- hub and node

: "${ULI_API_KEY:?}"
export ULI_API_KEY
export ULI_HUB=$HUB_URL

api() {
    curl -fsS --max-time 60 -H "Authorization: Bearer $ULI_API_KEY" "$@"
}

job_json() {
    api "$HUB_URL/v1/jobs/$1"
}

uli() {
    "$ULI_BIN" "$@"
}

start_hub() {
    mkdir -p "$HUB_DIR"
    "$ULI_BIN" hub --addr "127.0.0.1:$HUB_PORT" --dir "$HUB_DIR" >> "$LOG_DIR/hub.log" 2>&1 &
    HUB_PID=$!
    for _ in $(seq 1 30); do
        if api "$HUB_URL/v1/jobs" > /dev/null 2>&1; then return 0; fi
        kill -0 "$HUB_PID" 2>/dev/null || die "the hub exited; see $LOG_DIR/hub.log"
        sleep 1
    done
    die "the hub did not answer in 30 s"
}

node_live() {
    api "$HUB_URL/v1/nodes" 2> /dev/null | jq -e '[.. | objects | select(.live == true)] | length > 0' > /dev/null 2>&1
}

start_node() {
    mkdir -p "$NODE_DIR/adapters" "$NODE_DIR/jobs"
    echo "---- node start $(date -u +%FT%TZ)" >> "$LOG_DIR/node.log"
    "$NODE_BIN/uli-node" serve --model "$MODEL_DIR" --base-id "$BASE_ID" --port "$NODE_PORT" \
        --adapters "$NODE_DIR/adapters" --hub "$HUB_URL" --node-id "$NODE_ID" \
        --advertise "$NODE_URL" --jobs "$NODE_DIR/jobs" >> "$LOG_DIR/node.log" 2>&1 &
    NODE_PID=$!
    for _ in $(seq 1 300); do
        if node_live; then return 0; fi
        kill -0 "$NODE_PID" 2>/dev/null || die "the node exited; see $LOG_DIR/node.log"
        sleep 2
    done
    die "no live node after 600 s"
}

kill_node() {
    log "kill -9 node pid $NODE_PID"
    kill -9 "$NODE_PID" 2>/dev/null || true
    wait "$NODE_PID" 2>/dev/null || true
    NODE_PID=
}

check_pressure_if_enforced() {
    if [ "$SKIP_PRECONDITIONS" -eq 0 ]; then check_pressure; fi
}

HUB_PID=${FINISH_HUB_PID:?}

# ---------------------------------------------------------------- polling helpers

# wait_job NAME JQ_EXPR TIMEOUT_SECONDS: 0 when the expression is true on the job record, 1 on timeout,
# 2 when the job ended without the expression becoming true. A node that dies on its own is fatal.
wait_job() {
    local name=$1 expr=$2 timeout=$3 start rec state
    start=$(date +%s)
    while :; do
        rec=$(job_json "$name") || die "hub request failed for job $name"
        if echo "$rec" | jq -e "$expr" > /dev/null; then return 0; fi
        state=$(echo "$rec" | jq -r .state)
        case "$state" in succeeded | failed | cancelled) return 2 ;; esac
        if [ -n "$NODE_PID" ] && ! kill -0 "$NODE_PID" 2>/dev/null; then die "the node exited during $name"; fi
        if [ $(($(date +%s) - start)) -ge "$timeout" ]; then return 1; fi
        sleep "$POLL"
    done
}

# A succeeded job turns final when its adapter lands; the node reports the deletion on its next heartbeat, so this
# waits on dataDeleted itself rather than on the job's state.
wait_deleted() {
    local start
    start=$(date +%s)
    while :; do
        if [ "$(job_json "$1" | jq -r .dataDeleted)" = "true" ]; then return 0; fi
        if [ $(($(date +%s) - start)) -ge 120 ]; then return 1; fi
        sleep "$POLL"
    done
}

jobs_dir_empty() {
    for _ in $(seq 1 30); do
        if [ -z "$(ls -A "$NODE_DIR/jobs" 2> /dev/null)" ]; then return 0; fi
        sleep 2
    done
    return 1
}

verdict() {
    # verdict NAME RESULT(0 pass) DETAIL
    if [ "$2" -eq 0 ]; then
        log "$1 PASS $3"
    else
        log "$1 FAIL $3"
        FAILURES=$((FAILURES + 1))
    fi
}

submit() {
    # submit FILE NAME [uli submit flags]
    local file=$1 name=$2
    shift 2
    SUBMITTED=1
    uli submit "$file" --base "$BASE_ID" --name "$name" "$@" | tee -a "$LOG_DIR/submit.log"
}

start_watch() {
    uli watch "$1" >> "$LOG_DIR/watch-$1.log" 2>&1 &
    WATCH_PID=$!
}

finish_watch() {
    # finish_watch [WAIT_STATUS]: returns the exit status of `uli watch`; 0 means the job succeeded.
    # A non-zero WAIT_STATUS means the job did not end, so the watch is stopped instead of awaited.
    local rc=0
    if [ -n "$WATCH_PID" ] && [ "${1:-0}" -ne 0 ]; then
        stop_pid "$WATCH_PID"
    fi
    if [ -n "$WATCH_PID" ]; then
        wait "$WATCH_PID" || rc=$?
        WATCH_PID=
    fi
    return "$rc"
}

# ---------------------------------------------------------------- smoke run

smoke_run() {
    local rec writes n

    # S1: a tiny job with a checkpoint at every update.
    head -n 16 "$TRAIN" > "$STATE_DIR/smoke-tiny.jsonl"
    submit "$STATE_DIR/smoke-tiny.jsonl" smoke-tiny --epochs 1 --checkpoint-every 1
    writes=""
    local tries=0
    while [ "$tries" -lt 3600 ]; do
        rec=$(job_json smoke-tiny)
        writes="$writes $(echo "$rec" | jq -r '.checkpoint.writeSeconds // empty')"
        case "$(echo "$rec" | jq -r .state)" in succeeded | failed | cancelled) break ;; esac
        tries=$((tries + 1))
        sleep 1
    done
    rec=$(job_json smoke-tiny)
    echo "$rec" > "$LOG_DIR/smoke-tiny.json"
    local chat_code
    chat_code=$(curl -s -o "$LOG_DIR/smoke-tiny-chat.json" -w '%{http_code}' --max-time 120 \
        -H "Authorization: Bearer $ULI_API_KEY" -d '{"model":"'"$BASE_ID"':smoke-tiny","messages":[{"role":"user","content":"my card has not arrived"}],"max_tokens":16}' \
        "$HUB_URL/v1/chat/completions")
    wait_deleted smoke-tiny || true
    rec=$(job_json smoke-tiny)
    echo "$rec" > "$LOG_DIR/smoke-tiny.json"
    local slow
    slow=$(echo "$writes $(echo "$rec" | jq -r '.checkpoint.writeSeconds // 0')" | tr ' ' '\n' | grep -v '^$' \
        | awk '$1 > 0.25 { n++ } END { print n + 0 }')
    # The runner finishes the job when the last update completes, before the checkpoint cadence check, so the last
    # checkpoint is the largest multiple of the cadence below totals.updates (the cadence is 1 here).
    local last_checkpoint
    last_checkpoint=$(( ($(echo "$rec" | jq -r .totals.updates) - 1) / 1 * 1 ))
    n=1
    if [ "$(echo "$rec" | jq -r .state)" = "succeeded" ] && [ "$(echo "$rec" | jq -r '.checkpoint.updates')" = "$last_checkpoint" ] \
        && [ "$slow" = "0" ] && [ "$chat_code" = "200" ] && [ "$(echo "$rec" | jq -r .dataDeleted)" = "true" ]; then n=0; fi
    verdict S1 "$n" "state=$(echo "$rec" | jq -r .state) lastCheckpoint=$(echo "$rec" | jq -r '.checkpoint.updates') writes>0.25s=$slow chat=$chat_code dataDeleted=$(echo "$rec" | jq -r .dataDeleted)"
    jobs_dir_empty || verdict S1-jobs-dir 1 "node jobs directory not empty"

    # S2 and S3: the full dataset trains while a corrupted job waits behind it.
    submit "$TRAIN" smoke-b77
    head -n 8 "$TRAIN" > "$STATE_DIR/smoke-fail.jsonl"
    submit "$STATE_DIR/smoke-fail.jsonl" smoke-fail --epochs 1 --checkpoint-every 1
    wait_job smoke-b77 '(.progress.updates >= 2) and ((.losses | length) >= 2)' 3600 || die "smoke-b77 never reached 2 updates"
    local fail_id
    fail_id=$(job_json smoke-fail | jq -r .id)
    printf 'x' >> "$HUB_DIR/jobs/$fail_id/dataset.jsonl"
    uli cancel smoke-b77 | tee -a "$LOG_DIR/submit.log"
    wait_job smoke-b77 '.state == "cancelled"' 300 || true
    wait_deleted smoke-b77 || true
    wait_job smoke-fail '.state == "failed"' 900 || true
    wait_deleted smoke-fail || true
    job_json smoke-b77 > "$LOG_DIR/smoke-b77.json"
    job_json smoke-fail > "$LOG_DIR/smoke-fail.json"
    jobs_dir_empty || verdict S2-jobs-dir 1 "node jobs directory not empty"

    local want
    want=$(zcat < "$A1_EVENTS" | jq -c 'select(.kind == "micro_step_end") | .values.loss' \
        | awk 'NR <= 4 { a += $1 } NR > 4 && NR <= 8 { b += $1 } END { printf "%.9f %.9f", a / 4, b / 4 }')
    n=1
    local l0 l1 w0 w1
    l0=$(jq -r '.losses[0]' "$LOG_DIR/smoke-b77.json")
    l1=$(jq -r '.losses[1]' "$LOG_DIR/smoke-b77.json")
    w0=${want% *}
    w1=${want#* }
    if [ "$(jq -r .state "$LOG_DIR/smoke-b77.json")" = "cancelled" ] && [ "$(jq -r .dataDeleted "$LOG_DIR/smoke-b77.json")" = "true" ] \
        && awk -v a="$l0" -v b="$w0" -v c="$l1" -v d="$w1" 'BEGIN { x = a - b; y = c - d; if (x < 0) x = -x; if (y < 0) y = -y; exit !(x <= 1e-5 && y <= 1e-5) }'; then n=0; fi
    verdict S2 "$n" "state=$(jq -r .state "$LOG_DIR/smoke-b77.json") losses=[$l0 $l1] A1 means=[$w0 $w1]"

    n=1
    if [ "$(jq -r .state "$LOG_DIR/smoke-fail.json")" = "failed" ] \
        && jq -r .error "$LOG_DIR/smoke-fail.json" | grep -qi sha256 && [ "$(jq -r .dataDeleted "$LOG_DIR/smoke-fail.json")" = "true" ]; then n=0; fi
    verdict S3 "$n" "state=$(jq -r .state "$LOG_DIR/smoke-fail.json") error=$(jq -r .error "$LOG_DIR/smoke-fail.json")"

    # S4: SIGKILL the node mid-job and restart it.
    head -n 32 "$TRAIN" > "$STATE_DIR/smoke-resume.jsonl"
    submit "$STATE_DIR/smoke-resume.jsonl" smoke-resume --epochs 1 --checkpoint-every 2
    start_watch smoke-resume
    wait_job smoke-resume '(.checkpoint != null) and (.checkpoint.updates >= 2) and (.progress.updates >= 3)' 3600 \
        || die "smoke-resume never reached a checkpoint at 2 with update 3"
    job_json smoke-resume > "$LOG_DIR/smoke-resume-before-kill.json"
    kill_node
    sleep 10
    job_json smoke-resume > "$LOG_DIR/smoke-resume-after-kill.json"
    start_node
    local wrc=0
    wait_job smoke-resume '.state == "succeeded"' 3600 || wrc=$?
    finish_watch "$wrc" || true
    wait_deleted smoke-resume || true
    job_json smoke-resume > "$LOG_DIR/smoke-resume.json"
    local ck
    ck=$(jq -r '.checkpoint.updates' "$LOG_DIR/smoke-resume-after-kill.json")
    n=1
    if [ "$(jq -r .state "$LOG_DIR/smoke-resume.json")" = "succeeded" ] && [ "$(jq '.resumes | length' "$LOG_DIR/smoke-resume.json")" = "1" ] \
        && [ "$(jq -r '.resumes[0].fromUpdates' "$LOG_DIR/smoke-resume.json")" = "$ck" ] \
        && [ "$(jq '.losses | length' "$LOG_DIR/smoke-resume.json")" = "8" ]; then n=0; fi
    verdict S4 "$n" "state=$(jq -r .state "$LOG_DIR/smoke-resume.json") checkpoint=$ck resumes=$(jq -c '.resumes' "$LOG_DIR/smoke-resume.json") losses=$(jq '.losses | length' "$LOG_DIR/smoke-resume.json")"
    jobs_dir_empty || verdict S4-jobs-dir 1 "node jobs directory not empty"

    local deleted
    deleted=$(cat "$LOG_DIR"/smoke-tiny.json "$LOG_DIR"/smoke-b77.json "$LOG_DIR"/smoke-fail.json "$LOG_DIR"/smoke-resume.json \
        | jq -s '[.[] | .dataDeleted] | all')
    n=1
    if [ "$deleted" = "true" ]; then n=0; fi
    verdict A10-live-smoke "$n" "every smoke job dataDeleted=$deleted"
}

# ---------------------------------------------------------------- overnight run

# eval_counts FILE: prints "correct total" from `uli eval` output "(<c> of <t>)".
eval_counts() {
    sed -n 's/.*(\([0-9][0-9]*\) of \([0-9][0-9]*\)).*/\1 \2/p' "$1" | tail -n 1
}

# compare_adapters A B: array-by-array comparison of two safetensors files; prints "equal" or the largest
# absolute difference.
compare_adapters() {
    python3 -I - "$1" "$2" << 'PY'
import json, struct, sys

def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        data = f.read()
    return header, data

def values(dtype, raw):
    if dtype == "F32":
        return struct.unpack("<%df" % (len(raw) // 4), raw)
    if dtype == "F16":
        return struct.unpack("<%de" % (len(raw) // 2), raw)
    if dtype == "BF16":
        words = struct.unpack("<%dH" % (len(raw) // 2), raw)
        return struct.unpack("<%df" % len(words), b"".join(struct.pack("<I", w << 16) for w in words))
    return None

ha, da = load(sys.argv[1])
hb, db = load(sys.argv[2])
ha.pop("__metadata__", None)
hb.pop("__metadata__", None)
if set(ha) != set(hb):
    print("different arrays: only in first %s, only in second %s" % (sorted(set(ha) - set(hb))[:5], sorted(set(hb) - set(ha))[:5]))
    sys.exit(0)
worst, differing = 0.0, 0
for key in sorted(ha):
    a, b = ha[key], hb[key]
    ra = da[a["data_offsets"][0]:a["data_offsets"][1]]
    rb = db[b["data_offsets"][0]:b["data_offsets"][1]]
    if a["dtype"] != b["dtype"] or a["shape"] != b["shape"]:
        print("array %s differs in dtype or shape" % key)
        sys.exit(0)
    if ra == rb:
        continue
    differing += 1
    va, vb = values(a["dtype"], ra), values(b["dtype"], rb)
    if va is None:
        worst = float("inf")
    else:
        worst = max(worst, max(abs(x - y) for x, y in zip(va, vb)))
if differing == 0:
    print("equal (%d arrays)" % len(ha))
else:
    print("not equal: %d of %d arrays differ, largest absolute difference %g" % (differing, len(ha), worst))
PY
}

overnight_run() {
    local name rec pre post ck n rc
    name=banking77-$(date -u +%Y%m%d-%H%M%S)
    log "submit: $name at A1's configuration"
    submit "$TRAIN" "$name"
    start_watch "$name"

    # A7: SIGKILL the node once the hub holds a checkpoint at update 100 or later and the job reached update 110.
    wait_job "$name" '(.checkpoint != null) and (.checkpoint.updates >= 100) and (.progress.updates >= 110)' 43200 \
        || die "the job never reached a checkpoint at 100 with update 110"
    job_json "$name" > "$LOG_DIR/job-before-kill.json"
    kill_node
    sleep 10
    job_json "$name" > "$LOG_DIR/job-after-kill.json"
    log "restarting the node"
    start_node

    log "waiting for the job to end"
    rc=0
    wait_job "$name" '.state == "succeeded"' 43200 || rc=$?
    finish_watch "$rc" || log "uli watch exited non-zero"
    wait_deleted "$name" || true
    job_json "$name" > "$LOG_DIR/job-final.json"
    api "$HUB_URL/v1/nodes" > "$LOG_DIR/nodes.json"
    [ "$rc" -eq 0 ] || log "the job did not succeed (wait status $rc)"

    # A8: every fifth held-out row through the hub, the adapter with the query only, the base with the label list.
    # An eval that stops with an error still leaves its summary and answers; A8 then fails.
    local eval_rc=0
    if [ "$(jq -r .state "$LOG_DIR/job-final.json")" = "succeeded" ]; then
        uli eval "$BASE_ID:$name" "$HELDOUT" --every 5 --record "$name" --answers "$LOG_DIR/eval-adapter-answers.jsonl" \
            2>&1 | tee "$LOG_DIR/eval-adapter.txt" || eval_rc=1
        uli eval "$BASE_ID" "$HELDOUT" --every 5 --system-file "$BASE_SYSTEM" --record "$name" --answers "$LOG_DIR/eval-base-answers.jsonl" \
            2>&1 | tee "$LOG_DIR/eval-base.txt" || eval_rc=1
    else
        : > "$LOG_DIR/eval-adapter.txt"
        : > "$LOG_DIR/eval-base.txt"
    fi
    job_json "$name" > "$LOG_DIR/job-final.json"
    rec=$LOG_DIR/job-final.json
    pre=$LOG_DIR/job-before-kill.json
    post=$LOG_DIR/job-after-kill.json

    local ac at bc bt
    read -r ac at <<< "$(eval_counts "$LOG_DIR/eval-adapter.txt")"
    read -r bc bt <<< "$(eval_counts "$LOG_DIR/eval-base.txt")"
    ac=${ac:-0}; at=${at:-0}; bc=${bc:-0}; bt=${bt:-0}

    # A8: succeeded, 100 rows each, adapter correct at least base correct plus 15 points.
    n=1
    if [ "$eval_rc" -eq 0 ] && [ "$(jq -r .state "$rec")" = "succeeded" ] && [ "$at" -eq 100 ] && [ "$bt" -eq 100 ] \
        && [ $((ac * 100)) -ge $((bc * 100 + 15 * at)) ]; then n=0; fi
    A8_RESULT=$n
    verdict A8 "$n" "state=$(jq -r .state "$rec") adapter=$ac/$at base=$bc/$bt (need adapter >= base + 15 points on 100 rows) evalFailed=$eval_rc"

    # A7: the pre-kill record trains with a checkpoint; one resume from that checkpoint's updates; the job completes.
    ck=$(jq -r '.checkpoint.updates // 0' "$post")
    n=1
    if [ "$(jq -r .state "$pre")" = "training" ] && [ "$(jq -r '.checkpoint != null' "$pre")" = "true" ] \
        && [ "$(jq -r .state "$post")" = "training" ] \
        && [ "$(jq '.resumes | length' "$rec")" = "1" ] && [ "$(jq -r '.resumes[0].fromUpdates' "$rec")" = "$ck" ] \
        && [ "$(jq -r .state "$rec")" = "succeeded" ] \
        && [ "$(jq -r .progress.updates "$rec")" = "$(jq -r .totals.updates "$rec")" ] \
        && [ "$(jq -r .totals.updates "$rec")" = "1500" ] && [ "$(jq '.losses | length' "$rec")" = "1500" ] \
        && [ "$A8_RESULT" -eq 0 ]; then n=0; fi
    verdict A7 "$n" "before-kill=$(jq -r .state "$pre") checkpoint=$ck resumes=$(jq -c '.resumes' "$rec") updates=$(jq -r .progress.updates "$rec")/$(jq -r .totals.updates "$rec") losses=$(jq '.losses | length' "$rec") A8=$A8_RESULT"

    # A10 live part: no job files on the node, 20 training queries of 30+ characters nowhere under the node store,
    # and dataDeleted on the job.
    local found=0 q checked=0
    jobs_dir_empty || found=$((found + 1))
    while IFS= read -r q; do
        checked=$((checked + 1))
        if grep -rqF -e "$q" "$NODE_DIR" "$LOG_DIR/node.log" "$LOG_DIR/hub.log" 2> /dev/null; then found=$((found + 1)); fi
    done < <(jq -r 'select(.messages | length >= 2) | .messages[-2].content | select(length >= 30)' "$TRAIN" | head -n 20)
    n=1
    if [ "$found" -eq 0 ] && [ "$checked" -eq 20 ] && [ "$(jq -r .dataDeleted "$rec")" = "true" ]; then n=0; fi
    verdict A10-live "$n" "queries checked=$checked found=$found dataDeleted=$(jq -r .dataDeleted "$rec")"

    ADAPTER_COMPARE=$(compare_adapters "$A1_ADAPTER" "$HUB_DIR/adapters/$name/adapter.safetensors" 2>&1 || true)
    log "adapter versus A1 round 2: $ADAPTER_COMPARE"
    JOB_NAME=$name
}

finish_run() {
    local name rec pre post ck n rc
    name=${FINISH_JOB:?}
    SUBMITTED=1
    NODE_PID=${FINISH_NODE_PID:?}
    log "second restart: training paused by the memory-pressure gate since about 00:04 UTC; the run script was stopped without cleanup and this finish continues it"
    job_json "$name" > "$LOG_DIR/job-before-restart2.json"
    kill_node
    sleep 10
    job_json "$name" > "$LOG_DIR/job-after-restart2.json"
    log "restarting the node"
    start_node

    log "waiting for the job to end"
    rc=0
    wait_job "$name" '.state == "succeeded"' 43200 || rc=$?
    finish_watch "$rc" || log "uli watch exited non-zero"
    wait_deleted "$name" || true
    job_json "$name" > "$LOG_DIR/job-final.json"
    api "$HUB_URL/v1/nodes" > "$LOG_DIR/nodes.json"
    [ "$rc" -eq 0 ] || log "the job did not succeed (wait status $rc)"

    # A8: every fifth held-out row through the hub, the adapter with the query only, the base with the label list.
    # An eval that stops with an error still leaves its summary and answers; A8 then fails.
    local eval_rc=0
    if [ "$(jq -r .state "$LOG_DIR/job-final.json")" = "succeeded" ]; then
        uli eval "$BASE_ID:$name" "$HELDOUT" --every 5 --record "$name" --answers "$LOG_DIR/eval-adapter-answers.jsonl" \
            2>&1 | tee "$LOG_DIR/eval-adapter.txt" || eval_rc=1
        uli eval "$BASE_ID" "$HELDOUT" --every 5 --system-file "$BASE_SYSTEM" --record "$name" --answers "$LOG_DIR/eval-base-answers.jsonl" \
            2>&1 | tee "$LOG_DIR/eval-base.txt" || eval_rc=1
    else
        : > "$LOG_DIR/eval-adapter.txt"
        : > "$LOG_DIR/eval-base.txt"
    fi
    job_json "$name" > "$LOG_DIR/job-final.json"
    rec=$LOG_DIR/job-final.json
    pre=$LOG_DIR/job-before-kill.json
    post=$LOG_DIR/job-after-kill.json

    local ac at bc bt
    read -r ac at <<< "$(eval_counts "$LOG_DIR/eval-adapter.txt")"
    read -r bc bt <<< "$(eval_counts "$LOG_DIR/eval-base.txt")"
    ac=${ac:-0}; at=${at:-0}; bc=${bc:-0}; bt=${bt:-0}

    # A8: succeeded, 100 rows each, adapter correct at least base correct plus 15 points.
    n=1
    if [ "$eval_rc" -eq 0 ] && [ "$(jq -r .state "$rec")" = "succeeded" ] && [ "$at" -eq 100 ] && [ "$bt" -eq 100 ] \
        && [ $((ac * 100)) -ge $((bc * 100 + 15 * at)) ]; then n=0; fi
    A8_RESULT=$n
    verdict A8 "$n" "state=$(jq -r .state "$rec") adapter=$ac/$at base=$bc/$bt (need adapter >= base + 15 points on 100 rows) evalFailed=$eval_rc"

    # A7: the pre-kill record trains with a checkpoint; one resume from that checkpoint's updates; the job completes.
    ck=$(jq -r '.checkpoint.updates // 0' "$post")
    n=1
    if [ "$(jq -r .state "$pre")" = "training" ] && [ "$(jq -r '.checkpoint != null' "$pre")" = "true" ] \
        && [ "$(jq -r .state "$post")" = "training" ] \
        && [ "$(jq '.resumes | length' "$rec")" = "1" ] && [ "$(jq -r '.resumes[0].fromUpdates' "$rec")" = "$ck" ] \
        && [ "$(jq -r .state "$rec")" = "succeeded" ] \
        && [ "$(jq -r .progress.updates "$rec")" = "$(jq -r .totals.updates "$rec")" ] \
        && [ "$(jq -r .totals.updates "$rec")" = "1500" ] && [ "$(jq '.losses | length' "$rec")" = "1500" ] \
        && [ "$A8_RESULT" -eq 0 ]; then n=0; fi
    verdict A7 "$n" "before-kill=$(jq -r .state "$pre") checkpoint=$ck resumes=$(jq -c '.resumes' "$rec") updates=$(jq -r .progress.updates "$rec")/$(jq -r .totals.updates "$rec") losses=$(jq '.losses | length' "$rec") A8=$A8_RESULT"

    # A10 live part: no job files on the node, 20 training queries of 30+ characters nowhere under the node store,
    # and dataDeleted on the job.
    local found=0 q checked=0
    jobs_dir_empty || found=$((found + 1))
    while IFS= read -r q; do
        checked=$((checked + 1))
        if grep -rqF -e "$q" "$NODE_DIR" "$LOG_DIR/node.log" "$LOG_DIR/hub.log" 2> /dev/null; then found=$((found + 1)); fi
    done < <(jq -r 'select(.messages | length >= 2) | .messages[-2].content | select(length >= 30)' "$TRAIN" | head -n 20)
    n=1
    if [ "$found" -eq 0 ] && [ "$checked" -eq 20 ] && [ "$(jq -r .dataDeleted "$rec")" = "true" ]; then n=0; fi
    verdict A10-live "$n" "queries checked=$checked found=$found dataDeleted=$(jq -r .dataDeleted "$rec")"

    ADAPTER_COMPARE=$(compare_adapters "$A1_ADAPTER" "$HUB_DIR/adapters/$name/adapter.safetensors" 2>&1 || true)
    log "adapter versus A1 round 2: $ADAPTER_COMPARE"
    JOB_NAME=$name
}

A8_RESULT=1
ADAPTER_COMPARE=
JOB_NAME=

# ---------------------------------------------------------------- evidence bundle

write_bundle() {
    BUNDLING=1
    local clean=false
    [ -z "$(git -C "$ROOT" status --porcelain -- . ':!docs/reports/evidence')" ] && clean=true
    jq -n --arg commit "$(git -C "$ROOT" rev-parse HEAD)" --argjson clean "$clean" \
        --arg mode "$([ "$SMOKE" -eq 1 ] && echo smoke || echo overnight)" --arg job "$JOB_NAME" \
        --arg model "$(sysctl -n hw.model)" --argjson memBytes "$(sysctl -n hw.memsize)" \
        --arg os "$(sw_vers -productVersion)" --arg adapterCompare "$ADAPTER_COMPARE" \
        --arg skipped "$SKIP_PRECONDITIONS" --argjson failures "$FAILURES" --arg at "$(date -u +%FT%TZ)" \
        '{commit: $commit, cleanTree: $clean, mode: $mode, job: $job, machine: {model: $model, memoryBytes: $memBytes, macOS: $os},
          a1AdapterComparison: $adapterCompare, preconditionsSkipped: ($skipped == "1"), failures: $failures, finishedAt: $at}' \
        > "$LOG_DIR/metadata.json"
    stop_pid "$NODE_PID"
    NODE_PID=
    stop_pid "$HUB_PID"
    HUB_PID=
    local f listing
    listing=""
    for f in "$LOG_DIR"/*; do
        [ -f "$f" ] || continue
        listing="$listing$(shasum -a 256 < "$f" | cut -d' ' -f1)  $(basename "$f")"$'\n'
    done
    printf '%s' "$listing" | jq -R -s 'split("\n") | map(select(length > 0) | split("  ") | {(.[1]): .[0]}) | add' > "$LOG_DIR/manifest.json"
}

finish_run

write_bundle
if [ "$FAILURES" -eq 0 ]; then
    log "e2e: every verdict passed; evidence in $EVIDENCE_DIR"
    exit 0
fi
log "e2e: $FAILURES verdict(s) failed; evidence in $EVIDENCE_DIR"
exit 1
