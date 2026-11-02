#!/bin/bash
# Check the hub has at least one live node; alert a webhook on failure.
# Env: ULI_HUB (hub base URL), ULI_API_KEY, ULI_ALERT_WEBHOOK (optional, Slack-style {"text":...}).
# Exit 0 healthy, 1 on hub down or no live node. Accepts [..] or {"nodes":[..]}.
set -euo pipefail
hub=${ULI_HUB:?ULI_HUB not set}
key=${ULI_API_KEY:-}
hook=${ULI_ALERT_WEBHOOK:-}

fail() {
    echo "health: $1" >&2
    if [ -n "$hook" ]; then
        body=$(python3 -I -c 'import json,sys; print(json.dumps({"text":"uli health: "+sys.argv[1]}))' "$1")
        curl -s -m 10 -X POST -H 'Content-Type: application/json' -d "$body" "$hook" >/dev/null 2>&1 || true
    fi
    exit 1
}

resp=$(curl -fsS -m 10 -H "Authorization: Bearer $key" "$hub/v1/nodes" 2>/dev/null) || fail "hub unreachable"
live=$(printf '%s' "$resp" | python3 -I -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    print(-1); sys.exit(0)
if isinstance(d, dict):
    d = d.get("nodes", [])
print(sum(1 for n in d if isinstance(n, dict) and n.get("live")) if isinstance(d, list) else -1)
')
[ "$live" = "-1" ] && fail "bad response"
[ "$live" -ge 1 ] || fail "no live node"
echo "health: ok ($live live)"
