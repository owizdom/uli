#!/bin/bash
# The M3-A3 to M3-A7 run (design 0006 section 10.13) on the rented 24 GB Mac: a hub, the patched Darkbloom
# provider with the uli research host, a Banking77 job trained while the provider serves, the time-to-first-token
# series without and with training, the adapter eval, the base rows and the privacy check. It builds nothing.
#
# Usage: demo/m3-provider.sh [--help]
#
# Required environment:
#   PROVIDER   path to the patched darkbloom binary
#   ULI        path to the uli CLI (hub/bin/uli)
#   HUB        path to the hub binary (hub/bin/uli; `$HUB hub --addr --dir` starts it)
#   MODEL_ID   the provider's model id, passed to `darkbloom start --model`
#   A2_ARM1    path to arm 1 of the M3-A2 exit form (collect.py output of the unpatched provider)
#
# Optional environment (defaults in brackets):
#   PY [/opt/homebrew/bin/python3.11]   interpreter for scripts/m3/*.py
#   ULI_HOME [~/.uli]                   data, node store and models live below it
#   ULI_DATA_DIR [$ULI_HOME/data/banking77]   holds train.chat.jsonl and heldout.chat.jsonl
#   ULI_NODE_DIR [$ULI_HOME/node]       the provider's ULI_ADAPTERS_DIR and ULI_JOBS_DIR live below it
#   ULI_EVIDENCE_DIR [<repo>/docs/reports/evidence/<UTC date>-m3-a3-a7]
#   ULI_HUB_PORT [8080], PROVIDER_PORT [8000], ULI_POLL_SECONDS [10]
#
# The provider config needs [backend] mtp_mode = "off" (design 0006 section 10.7). DARKBLOOM_ULI_ZERO_LOAD_HEADROOM
# is removed from the provider's environment. The script does not refuse a dirty tree. Exit status 0 means M3-A3
# to M3-A7 passed; any failure exits 1 after writing the evidence bundle.

set -euo pipefail

# The headroom switch as the script saw it, before it is removed from the provider's environment (M3-A6).
ORIG_HEADROOM=${DARKBLOOM_ULI_ZERO_LOAD_HEADROOM:-}
ROOT=$(cd "$(dirname "$0")/.." && pwd)

usage() {
    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//' >&2
}

for arg in "$@"; do
    case "$arg" in
        --help | -h) usage; exit 0 ;;
        *) echo "m3-provider: unknown argument '$arg'" >&2; usage; exit 2 ;;
    esac
done

PY=${PY:-/opt/homebrew/bin/python3.11}
ULI_HOME=${ULI_HOME:-$HOME/.uli}
DATA_DIR=${ULI_DATA_DIR:-$ULI_HOME/data/banking77}
NODE_DIR=${ULI_NODE_DIR:-$ULI_HOME/node}
HUB_PORT=${ULI_HUB_PORT:-8080}
PROVIDER_PORT=${PROVIDER_PORT:-8000}
POLL=${ULI_POLL_SECONDS:-10}
BASE_ID=${BASE_ID:-$MODEL_ID}  # base requests must name the slot id the provider serves
NODE_ID=m3-provider
DAY=$(date -u +%Y-%m-%d)
EVIDENCE_DIR=${ULI_EVIDENCE_DIR:-$ROOT/docs/reports/evidence/$DAY-m3-a3-a7}
HUB_URL=http://127.0.0.1:$HUB_PORT
PROVIDER_URL=http://127.0.0.1:$PROVIDER_PORT
M3=$ROOT/scripts/m3
TRAIN=$DATA_DIR/train.chat.jsonl
HELDOUT=$DATA_DIR/heldout.chat.jsonl
LOG_DIR=$EVIDENCE_DIR
HUB_DIR=
HUB_PID=
PROVIDER_PID=
WATCH_PID=
FAILURES=0
SUBMITTED=0
BUNDLING=0
JOB_NAME=
SUMMARY=

# ---------------------------------------------------------------- logging and cleanup

log() {
    local line
    line="$(date -u +%H:%M:%S) $*"
    echo "$line"
    if [ -d "$LOG_DIR" ]; then echo "$line" >> "$LOG_DIR/m3-provider.log"; fi
}

# die MESSAGE: once a job was submitted, a failure still writes the metadata and manifest before it exits.
die() {
    echo "m3-provider: $*" >&2
    if [ "$SUBMITTED" -eq 1 ] && [ "$BUNDLING" -eq 0 ]; then
        FAILURES=$((FAILURES + 1))
        log "m3-provider: aborted: $*"
        write_bundle || true
    fi
    exit 1
}

stop_pid() {
    local pid=$1
    if [ -z "$pid" ] || ! kill -0 "$pid" 2> /dev/null; then return 0; fi
    kill "$pid" 2> /dev/null || true
    for _ in $(seq 1 20); do
        kill -0 "$pid" 2> /dev/null || return 0
        sleep 1
    done
    kill -9 "$pid" 2> /dev/null || true
}

# shellcheck disable=SC2329  # runs through the EXIT trap
cleanup() {
    local status=$?
    trap - EXIT
    stop_pid "$WATCH_PID"
    stop_pid "$PROVIDER_PID"
    stop_pid "$HUB_PID"
    if [ -n "$HUB_DIR" ] && [ -d "$HUB_DIR" ]; then rm -rf "$HUB_DIR"; fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# ---------------------------------------------------------------- preconditions

for t in jq curl shasum awk grep sysctl sw_vers; do
    command -v "$t" > /dev/null || die "missing tool: $t"
done
for var in PROVIDER ULI HUB MODEL_ID A2_ARM1; do
    [ -n "${!var:-}" ] || die "$var is not set; see --help"
done
[ -x "$PROVIDER" ] || die "PROVIDER is not an executable file: $PROVIDER"
[ -x "$ULI" ] || die "ULI is not an executable file: $ULI"
[ -x "$HUB" ] || die "HUB is not an executable file: $HUB"
[ -x "$PY" ] || die "PY is not an executable file: $PY"
[ -f "$A2_ARM1" ] || die "A2_ARM1 is not a file: $A2_ARM1"
[ -f "$TRAIN" ] && [ -f "$HELDOUT" ] || die "no chat data in $DATA_DIR; run demo/banking77/to_chat.py --dir $DATA_DIR"
for p in "$HUB_PORT" "$PROVIDER_PORT"; do
    if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$p/"; then die "port $p is already in use"; fi
done
[ ! -e "$EVIDENCE_DIR" ] || die "evidence directory exists: $EVIDENCE_DIR (set ULI_EVIDENCE_DIR)"
mkdir -p "$EVIDENCE_DIR"
log "m3-provider start: evidence $EVIDENCE_DIR"

# ---------------------------------------------------------------- hub

ULI_API_KEY=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')
export ULI_API_KEY
export ULI_HUB=$HUB_URL

api() {
    curl -fsS --max-time 60 -H "Authorization: Bearer $ULI_API_KEY" "$@"
}

job_json() {
    api "$HUB_URL/v1/jobs/$1"
}

# job_to NAME FILE: saves the job record; a hub failure goes through die so the bundle is still written.
job_to() {
    local rec
    rec=$(job_json "$1") || die "hub request failed for job $1"
    printf '%s\n' "$rec" > "$2"
}

# wait_terminal NAME: re-polls the job record every POLL seconds until the state is succeeded, failed or
# cancelled; transient failures are retried, 10 in a row are fatal.
wait_terminal() {
    local rec state fails=0
    while :; do
        if rec=$(job_json "$1" 2> /dev/null); then
            fails=0
            state=$(echo "$rec" | jq -r .state 2> /dev/null || echo "")
            case "$state" in succeeded | failed | cancelled) return 0 ;; esac
        else
            fails=$((fails + 1))
            [ "$fails" -lt 10 ] || die "10 consecutive hub failures polling job $1"
        fi
        sleep "$POLL"
    done
}

node_live() {
    api "$HUB_URL/v1/nodes" 2> /dev/null | jq -e '[.. | objects | select(.live == true)] | length > 0' > /dev/null 2>&1
}

start_hub() {
    HUB_DIR=$(mktemp -d "${TMPDIR:-/tmp}/m3-hub.XXXXXX")
    "$HUB" hub --addr "127.0.0.1:$HUB_PORT" --dir "$HUB_DIR" >> "$LOG_DIR/hub.log" 2>&1 &
    HUB_PID=$!
    for _ in $(seq 1 30); do
        if api "$HUB_URL/v1/jobs" > /dev/null 2>&1; then return 0; fi
        kill -0 "$HUB_PID" 2> /dev/null || die "the hub exited; see $LOG_DIR/hub.log"
        sleep 1
    done
    die "the hub did not answer in 30 s"
}

# ---------------------------------------------------------------- provider

start_provider() {
    mkdir -p "$NODE_DIR/adapters" "$NODE_DIR/jobs"
    # The provider's load gate counts the page cache left by earlier model loads as unavailable; on the 24 GB
    # cloud Mac a load was refused until purge.
    sudo -n purge || log "warning: purge failed"
    env -u DARKBLOOM_ULI_ZERO_LOAD_HEADROOM \
        DARKBLOOM_ULI_RESEARCH=1 ULI_HUB_URL="$HUB_URL" ULI_BASE_ID="$BASE_ID" ULI_API_KEY="$ULI_API_KEY" \
        ULI_NODE_ID="$NODE_ID" ULI_ADAPTERS_DIR="$NODE_DIR/adapters" ULI_JOBS_DIR="$NODE_DIR/jobs" \
        "$PROVIDER" start --local --no-auth --port "$PROVIDER_PORT" --model "$MODEL_ID" \
        > "$LOG_DIR/provider.stdout.log" 2> "$LOG_DIR/provider.log" &
    PROVIDER_PID=$!
    # The model load comes first; allow 30 minutes for the marker.
    for _ in $(seq 1 900); do
        if grep -qF "uli-research: attached" "$LOG_DIR/provider.log" 2> /dev/null; then break; fi
        kill -0 "$PROVIDER_PID" 2> /dev/null || die "the provider exited; see $LOG_DIR/provider.log"
        sleep 2
    done
    grep -qF "uli-research: attached" "$LOG_DIR/provider.log" || die "no 'uli-research: attached' in 1800 s"
    for _ in $(seq 1 150); do
        if node_live; then return 0; fi
        kill -0 "$PROVIDER_PID" 2> /dev/null || die "the provider exited; see $LOG_DIR/provider.log"
        sleep 2
    done
    die "no live node in the hub after 300 s"
}

# ---------------------------------------------------------------- helpers

# wait_job NAME JQ_EXPR TIMEOUT_SECONDS: 0 when the expression is true on the job record, 1 on timeout,
# 2 when the job ended without the expression becoming true. A provider that dies is fatal.
wait_job() {
    local name=$1 expr=$2 timeout=$3 start rec state
    start=$(date +%s)
    while :; do
        rec=$(job_json "$name") || die "hub request failed for job $name"
        if echo "$rec" | jq -e "$expr" > /dev/null; then return 0; fi
        state=$(echo "$rec" | jq -r .state)
        case "$state" in succeeded | failed | cancelled) return 2 ;; esac
        kill -0 "$PROVIDER_PID" 2> /dev/null || die "the provider exited during $name"
        if [ $(($(date +%s) - start)) -ge "$timeout" ]; then return 1; fi
        sleep "$POLL"
    done
}

wait_deleted() {
    local start
    start=$(date +%s)
    while :; do
        if [ "$(job_json "$1" | jq -r .dataDeleted)" = "true" ]; then return 0; fi
        if [ $(($(date +%s) - start)) -ge 120 ]; then return 1; fi
        sleep "$POLL"
    done
}

# verdict NAME RESULT(0 pass) DETAIL
verdict() {
    if [ "$2" -eq 0 ]; then
        log "$1 PASS $3"
        SUMMARY="$SUMMARY$1 PASS"$'\n'
    else
        log "$1 FAIL $3"
        SUMMARY="$SUMMARY$1 FAIL"$'\n'
        FAILURES=$((FAILURES + 1))
    fi
}

# run_check NAME ARGS...: runs scripts/m3/check_e2e.py, keeps its output, returns its status.
run_check() {
    local name=$1 out rc=0
    shift
    out=$("$PY" -I "$M3/check_e2e.py" "$@" 2>&1) || rc=$?
    echo "$out" | tee -a "$LOG_DIR/checks.log"
    verdict "$name" "$rc" "see checks.log"
    return 0
}

# eval_counts FILE: prints "correct total" from `uli eval` output "(<c> of <t>)".
eval_counts() {
    sed -n 's/.*(\([0-9][0-9]*\) of \([0-9][0-9]*\)).*/\1 \2/p' "$1" | tail -n 1
}

# ---------------------------------------------------------------- evidence bundle

write_bundle() {
    BUNDLING=1
    local clean=false commit
    commit=$(git -C "$ROOT" rev-parse HEAD 2> /dev/null || echo unknown)
    if [ -z "$(git -C "$ROOT" status --porcelain -- . ':!docs/reports/evidence' 2> /dev/null || echo x)" ]; then clean=true; fi
    jq -n --arg commit "$commit" --argjson clean "$clean" --arg job "$JOB_NAME" --arg model "$(sysctl -n hw.model)" \
        --argjson memBytes "$(sysctl -n hw.memsize)" --arg os "$(sw_vers -productVersion)" \
        --arg modelId "$MODEL_ID" --argjson failures "$FAILURES" --arg at "$(date -u +%FT%TZ)" \
        '{commit: $commit, cleanTree: $clean, job: $job, providerModelId: $modelId,
          machine: {model: $model, memoryBytes: $memBytes, macOS: $os}, failures: $failures, finishedAt: $at}' \
        > "$LOG_DIR/metadata.json"
    stop_pid "$PROVIDER_PID"
    PROVIDER_PID=
    stop_pid "$HUB_PID"
    HUB_PID=
    local f listing
    listing=""
    for f in "$LOG_DIR"/*; do
        [ -f "$f" ] || continue
        [ "$(basename "$f")" = "manifest.json" ] && continue
        listing="$listing$(shasum -a 256 < "$f" | cut -d' ' -f1)  $(basename "$f")"$'\n'
    done
    printf '%s' "$listing" | jq -R -s 'split("\n") | map(select(length > 0) | split("  ") | {(.[1]): .[0]}) | add' > "$LOG_DIR/manifest.json"
}

# ---------------------------------------------------------------- the run

log "hub: starting on $HUB_URL"
start_hub
log "provider: starting, model $MODEL_ID, base $BASE_ID"
start_provider

# Step 2: A4 without training.
log "step 2: 120 requests, no training"
"$PY" -I "$M3/ttft.py" run "$PROVIDER_URL" "$BASE_ID" "$LOG_DIR/ttft-no-train.json" --data "$HELDOUT" --count 120 --interval 5 \
    || die "the no-train ttft run failed"

# Step 3: submit.
JOB_NAME=m3-banking77-$(date -u +%Y%m%d-%H%M%S)
log "step 3: submit $JOB_NAME"
SUBMITTED=1
"$ULI" submit "$TRAIN" --base "$BASE_ID" --name "$JOB_NAME" 2>&1 | tee -a "$LOG_DIR/submit.log" || die "uli submit failed"

# Step 4: A4 with training, once the job reports 10 updates.
rc=0
wait_job "$JOB_NAME" '.progress.updates >= 10' 14400 || rc=$?
[ "$rc" -eq 0 ] || die "the job never reached 10 updates (wait status $rc)"
job_to "$JOB_NAME" "$LOG_DIR/job-at-10.json"
log "step 4: 120 requests, training"
"$PY" -I "$M3/ttft.py" run "$PROVIDER_URL" "$BASE_ID" "$LOG_DIR/ttft-train.json" --data "$HELDOUT" --count 120 --interval 5 \
    || die "the training ttft run failed"

# Step 5: watch to the end, eval, collect the base rows.
log "step 5: watching $JOB_NAME"
wrc=0
"$ULI" watch "$JOB_NAME" >> "$LOG_DIR/watch.log" 2>&1 || wrc=$?
# runWatch returns on any failed hub GET, so a watch that exits early is not the end of the job.
wait_terminal "$JOB_NAME"
wait_deleted "$JOB_NAME" || log "dataDeleted did not turn true in 120 s"
job_to "$JOB_NAME" "$LOG_DIR/job-final.json"
api "$HUB_URL/v1/nodes" > "$LOG_DIR/nodes.json" || true
[ "$wrc" -eq 0 ] || log "uli watch exited $wrc"

EVAL_RC=0
if [ "$(jq -r .state "$LOG_DIR/job-final.json")" = "succeeded" ]; then
    log "step 5: eval $BASE_ID:$JOB_NAME"
    "$ULI" eval "$BASE_ID:$JOB_NAME" "$HELDOUT" --every 5 --record "$JOB_NAME" --answers "$LOG_DIR/eval-adapter-answers.jsonl" \
        2>&1 | tee "$LOG_DIR/eval-adapter.txt" || EVAL_RC=1
else
    : > "$LOG_DIR/eval-adapter.txt"
    EVAL_RC=1
fi
job_to "$JOB_NAME" "$LOG_DIR/job-final.json"
read -r AC AT <<< "$(eval_counts "$LOG_DIR/eval-adapter.txt")"
AC=${AC:-0}
AT=${AT:-0}
ACCURACY=$(awk -v c="$AC" -v t="$AT" 'BEGIN { if (t > 0) printf "%.2f", c * 100 / t; else print 0 }')
log "adapter accuracy $ACCURACY ($AC of $AT), evalFailed=$EVAL_RC"

log "step 5: base rows through the provider"
BASE_RC=0
"$PY" -I "$M3/collect.py" "$PROVIDER_URL" "$BASE_ID" "$LOG_DIR/base-rows.json" --data "$HELDOUT" \
    2>&1 | tee -a "$LOG_DIR/checks.log" || BASE_RC=1

# Step 6: the A10 live part. The first 20 training queries of 30 characters or more.
{ jq -r 'select(.messages | length >= 2) | .messages[-2].content | select(length >= 30)' "$TRAIN" | head -n 20; } \
    > "$LOG_DIR/training-queries.txt" 2> /dev/null || true
grep -iE 'uli-research: attached|retire' "$LOG_DIR/provider.log" > "$LOG_DIR/attach-retire-lines.txt" || true

# ---------------------------------------------------------------- verdicts

log "checks"
# The scans read the provider's stdout and stderr, and the hub log for the leak scan.
cat "$LOG_DIR/provider.log" "$LOG_DIR/provider.stdout.log" > "$LOG_DIR/scan-provider.log"
cat "$LOG_DIR/scan-provider.log" "$LOG_DIR/hub.log" > "$LOG_DIR/scan-all.log"
run_check M3-A3 a3 "$LOG_DIR/job-final.json" "$LOG_DIR/scan-provider.log"
run_check M3-A4 a4 "$LOG_DIR/ttft-no-train.json" "$LOG_DIR/ttft-train.json"
if [ "$EVAL_RC" -ne 0 ] || [ "$AT" -ne 100 ] || [ "$BASE_RC" -ne 0 ]; then
    verdict M3-A5 1 "eval or base collection failed (evalFailed=$EVAL_RC rows=$AT baseFailed=$BASE_RC)"
else
    run_check M3-A5 a5 "$ACCURACY" "$A2_ARM1" "$LOG_DIR/base-rows.json" "$LOG_DIR/provider.log"
fi
run_check M3-A7 a7 "$NODE_DIR/jobs" "$LOG_DIR/training-queries.txt" "$NODE_DIR" "$LOG_DIR/scan-all.log"
n=1
if [ "$(jq -r .dataDeleted "$LOG_DIR/job-final.json")" = "true" ]; then n=0; fi
verdict A10-live-dataDeleted "$n" "dataDeleted=$(jq -r .dataDeleted "$LOG_DIR/job-final.json")"
# M3-A6: A3 to A5 in this run, on 24 GB, without the headroom switch (seen by this script, removed for the provider).
a_word() { case "$SUMMARY" in *"$1 FAIL"*) echo fail ;; *"$1 PASS"*) echo pass ;; *) echo fail ;; esac; }
n=0
"$PY" -I "$M3/check_e2e.py" a6 "$(sysctl -n hw.memsize)" "${ORIG_HEADROOM:--}" \
    "$(a_word M3-A3)" "$(a_word M3-A4)" "$(a_word M3-A5)" 2>&1 | tee -a "$LOG_DIR/checks.log" || n=1
verdict M3-A6 "$n" "see checks.log"

# The final lines go to the log before the bundle hashes it; after the bundle they go to stdout only.
if [ "$FAILURES" -eq 0 ]; then
    FINAL="m3-provider: every verdict passed; evidence in $EVIDENCE_DIR"
    STATUS=0
else
    FINAL="m3-provider: $FAILURES verdict(s) failed; evidence in $EVIDENCE_DIR"
    STATUS=1
fi
log "summary: $(printf '%s' "$SUMMARY" | tr '\n' ';')"
log "$FINAL"
write_bundle
echo
echo "summary:"
printf '%s' "$SUMMARY"
echo "$FINAL"
exit "$STATUS"
