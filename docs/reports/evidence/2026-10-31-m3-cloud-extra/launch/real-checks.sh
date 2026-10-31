#!/bin/bash
# M3-A2 exit form, L2, P1 on the cloud Mac. One server at a time; nothing else runs.
set -uo pipefail
PY=$(~/.local/bin/uv python find 3.11)
M=~/uli/scripts/m3
OUT=~/m3/real; mkdir -p $OUT
MODEL=Qwen3.5-9B
ADAPTER=banking77-20261029-184325
PATCHED=~/uli/vendor/d-inference/provider-swift/.build/arm64-apple-macosx/debug/darkbloom
BASE=~/uli-base/vendor/d-inference/provider-swift/.build/arm64-apple-macosx/debug/darkbloom
cp ~/xfer/provider-mlx.metallib $(dirname $BASE)/mlx.metallib
unset DARKBLOOM_ULI_RESEARCH DARKBLOOM_ULI_ZERO_LOAD_HEADROOM ULI_HUB_URL

wait_ready() { # url name pid
  for i in $(seq 1 240); do
    kill -0 $3 2>/dev/null || { echo "$2 died"; return 1; }
    curl -sf "$1/v1/models" >/dev/null 2>&1 && return 0
    sleep 2
  done; echo "$2 not ready"; return 1; }
stop() { kill $1 2>/dev/null; wait $1 2>/dev/null; sleep 5; sudo purge; }

sudo purge
echo "== arm1 unpatched $(date -u +%FT%TZ)"
$BASE start --local --no-auth --port 8000 --model $MODEL > $OUT/arm1.out 2> $OUT/arm1.err & P=$!
wait_ready http://127.0.0.1:8000 arm1 $P && $PY $M/collect.py http://127.0.0.1:8000 $MODEL $OUT/arm1.json; echo "collect arm1 exit=$?"
stop $P

echo "== arm2 patched+flag $(date -u +%FT%TZ)"
DARKBLOOM_ULI_RESEARCH=1 $PATCHED start --local --no-auth --port 8000 --model $MODEL > $OUT/arm2.out 2> $OUT/arm2.err & P=$!
wait_ready http://127.0.0.1:8000 arm2 $P && {
  $PY $M/collect.py http://127.0.0.1:8000 $MODEL $OUT/arm2.json; echo "collect arm2 exit=$?"
  $PY $M/collect.py http://127.0.0.1:8000 $MODEL:$ADAPTER $OUT/l2-adapter.json; echo "collect l2 exit=$?"; }
stop $P

echo "== uli-node aee6ebb6 $(date -u +%FT%TZ)"
~/uli/node/.build/arm64-apple-macosx/release/uli-node serve --port 8081 --base-id $MODEL > $OUT/node.out 2> $OUT/node.err & P=$!
wait_ready http://127.0.0.1:8081 node $P && $PY $M/collect.py http://127.0.0.1:8081 $MODEL $OUT/node.json --no-logprobs; echo "collect node exit=$?"
stop $P

echo "== checks $(date -u +%FT%TZ)"
$PY $M/check_a2.py $OUT/arm1.json $OUT/arm2.json $OUT/arm2.err; echo "A2 exit=$?"
$PY $M/check_l2.py $OUT/l2-adapter.json $OUT/arm2.json; echo "L2 exit=$?"
$PY $M/check_p1.py $OUT/node.json $OUT/arm2.json; echo "P1 exit=$?"
