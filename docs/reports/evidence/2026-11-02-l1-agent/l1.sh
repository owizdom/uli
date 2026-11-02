#!/bin/bash
# L1 (design 0007 section 5): Claude Code, given only the uli skill and `uli mcp` added with
# `claude mcp add`, trains, follows, grades and chats with an adapter with no human step.
# Scratch hub and node; the user's ~/.uli store is not touched. Evidence goes to $EVID.
set -euo pipefail

L=$(cd "$(dirname "$0")" && pwd)
ROOT=/Users/macbook/Desktop/code/uli
EVID=$ROOT/docs/reports/evidence/2026-11-02-l1-agent
MODEL_DIR=$HOME/.uli/models/Qwen3.5-9B-MLX-4bit-mtp
BASE_ID=qwen3.5-9b
HUB_PORT=18180
NODE_PORT=18181
HUB_URL=http://127.0.0.1:$HUB_PORT
NODE_BIN=$(cd "$ROOT/node" && swift build -c release --show-bin-path)
mkdir -p "$EVID" "$L/logs"

ULI_API_KEY=$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')
export ULI_API_KEY ULI_HUB=$HUB_URL
api() { curl -fsS --max-time 60 -H "Authorization: Bearer $ULI_API_KEY" "$@"; }
log() { echo "l1: $(date -u +%FT%TZ) $*" | tee -a "$L/logs/l1.log"; }

cleanup() {
    log "cleanup"
    (cd "$L/work" && claude mcp remove uli -s local >> "$L/logs/l1.log" 2>&1) || true
    [ -n "${NODE_PID:-}" ] && kill "$NODE_PID" 2>/dev/null || true
    [ -n "${HUB_PID:-}" ] && kill "$HUB_PID" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT

log "commit $(git -C "$ROOT" rev-parse HEAD), tree $(git -C "$ROOT" status --porcelain | wc -l | tr -d ' ') dirty entries"
log "memory: $(memory_pressure | grep -i 'free percentage')"

"$L/uli" hub --addr "127.0.0.1:$HUB_PORT" --dir "$L/hub" >> "$L/logs/hub.log" 2>&1 &
HUB_PID=$!
for _ in $(seq 1 30); do api "$HUB_URL/v1/jobs" > /dev/null 2>&1 && break; sleep 1; done
log "hub up, pid $HUB_PID"

"$NODE_BIN/uli-node" serve --model "$MODEL_DIR" --base-id "$BASE_ID" --port "$NODE_PORT" \
    --adapters "$L/node/adapters" --hub "$HUB_URL" --node-id l1-node \
    --advertise "http://127.0.0.1:$NODE_PORT" --jobs "$L/node/jobs" >> "$L/logs/node.log" 2>&1 &
NODE_PID=$!
for _ in $(seq 1 300); do
    api "$HUB_URL/v1/nodes" 2> /dev/null | jq -e '[.. | objects | select(.live == true)] | length > 0' > /dev/null 2>&1 && break
    kill -0 "$NODE_PID" 2>/dev/null || { log "node exited"; exit 1; }
    sleep 2
done
log "node live, pid $NODE_PID"

cp "$ROOT/skills/uli/SKILL.md" "$L/work/.claude/skills/uli/SKILL.md"
(cd "$L/work" && claude mcp add -s local uli -e ULI_HUB="$HUB_URL" -e ULI_API_KEY="$ULI_API_KEY" -- "$L/uli" mcp) >> "$L/logs/l1.log" 2>&1
(cd "$L/work" && claude mcp list) 2>&1 | grep -v "$ULI_API_KEY" | tee -a "$L/logs/l1.log"

PROMPT="Use the uli skill. I want a Banking77 intent classifier. The training file is $L/data/train200.jsonl and the held-out file is $L/data/heldout.jsonl. Train an adapter named l1-banking77 on the base that the live node holds, for 1 epoch. Follow the job until it ends. Then grade the adapter and the base on the held-out file, and chat once with the adapter, asking: I still have not received my new card, what should I do? Finish with a short report: the job id, its final state, both accuracies, and the chat answer."
printf '%s\n' "$PROMPT" > "$EVID/prompt.txt"

log "agent start"
set +e
(cd "$L/work" && claude -p "$PROMPT" --output-format stream-json --verbose \
    --allowedTools "mcp__uli" "Skill" "Bash(sleep *)" --add-dir "$L/data") > "$L/logs/agent.jsonl" 2> "$L/logs/agent.stderr"
AGENT_EXIT=$?
set -e
log "agent exit $AGENT_EXIT"

api "$HUB_URL/v1/jobs" > "$EVID/jobs.json" || true
JOB=$(jq -r '[.. | objects | select(.name? == "l1-banking77")][0].id // empty' "$EVID/jobs.json")
[ -n "$JOB" ] && api "$HUB_URL/v1/jobs/$JOB" > "$EVID/job.json" || true
api "$HUB_URL/v1/nodes" > "$EVID/nodes.json" || true
grep -v "$ULI_API_KEY" "$L/logs/agent.jsonl" > "$EVID/transcript.jsonl" || true
grep -c "$ULI_API_KEY" "$EVID/transcript.jsonl" "$EVID"/*.json 2>/dev/null | tee -a "$L/logs/l1.log" || true
cp "$L/logs/l1.log" "$EVID/l1.log"
cp "$0" "$EVID/l1.sh"
log "done, job ${JOB:-none}"
