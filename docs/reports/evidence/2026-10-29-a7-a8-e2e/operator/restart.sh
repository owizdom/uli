#!/bin/bash
# Second node restart for the overnight run: stop the run script without its EXIT cleanup (hub and watch keep
# running), then continue the run with finish.sh, which SIGKILLs the stalled node, restarts it and runs the A8, A7
# and A10 steps unchanged.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
KEY=$(ps eww -p 5594 -o command= | tr ' ' '\n' | sed -n 's/^ULI_API_KEY=//p')
[ -n "$KEY" ] || { echo "no hub key"; exit 1; }
kill -9 5639 5534
kill 5535 2> /dev/null || true
export ULI_API_KEY=$KEY ULI_A1_RUNS=/Users/macbook/Desktop/code/uli/runs \
    ULI_EVIDENCE_DIR=/Users/macbook/Desktop/code/uli-wt/m2-int/docs/reports/evidence/2026-10-29-a7-a8-e2e \
    FINISH_JOB=banking77-20261029-184325 FINISH_NODE_PID=9774 FINISH_HUB_PID=5594
exec caffeinate -dimsu bash "$D/finish.sh"
