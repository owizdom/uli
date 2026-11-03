#!/bin/bash
# HC1: health.sh exits 0 with a live node, 1 with hub down, 1 with no live node,
# and posts to the webhook only on failure. Offline, local python3 server.
# Usage: scripts/alpha/test_health.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# ULI_HEALTH_SRC points the suite at a mutated copy of health.sh (mutation proofs).
health=${ULI_HEALTH_SRC:-$here/health.sh}
tmp=$(mktemp -d); pids=()
trap 'for p in "${pids[@]:-}"; do [ -n "$p" ] && kill "$p" 2>/dev/null; done; rm -rf "$tmp"' EXIT
fail=0
check() { local name=$1; shift; if "$@"; then echo "ok   $name"; else echo "FAIL $name"; fail=1; fi; }

cat > "$tmp/server.py" <<'PY'
import http.server, sys, json
body_file, hook_file, port_file = sys.argv[1:4]
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path != "/v1/nodes" or self.headers.get("Authorization") != "Bearer testkey":
            self.send_response(401); self.end_headers(); return
        b = open(body_file, "rb").read()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        with open(hook_file, "ab") as f: f.write(self.rfile.read(n) + b"\n")
        self.send_response(200); self.end_headers()
s = http.server.HTTPServer(("127.0.0.1", 0), H)
open(port_file, "w").write(str(s.server_port))
s.serve_forever()
PY
echo '[{"id":"n1","base":"qwen3.5-9b","live":true}]' > "$tmp/body.json"
: > "$tmp/hook.log"
python3 -I "$tmp/server.py" "$tmp/body.json" "$tmp/hook.log" "$tmp/port" & pids+=($!)
for _ in $(seq 1 50); do [ -s "$tmp/port" ] && break; sleep 0.1; done
port=$(cat "$tmp/port" 2>/dev/null)
hub=http://127.0.0.1:$port
run() { ULI_HUB=$1 ULI_API_KEY=${3:-testkey} ULI_ALERT_WEBHOOK=${2:-} bash "$health" >"$tmp/out" 2>&1; }
hooks() { wc -l < "$tmp/hook.log" | tr -d ' '; }

c_live() { : > "$tmp/hook.log"; run "$hub" "$hub/hook"; [ $? -eq 0 ] && [ "$(hooks)" = 0 ]; }
c_down() { : > "$tmp/hook.log"; run "http://127.0.0.1:1" "$hub/hook"; [ $? -eq 1 ] && [ -s "$tmp/out" ] && [ "$(hooks)" = 1 ] \
    && grep -q '"text"' "$tmp/hook.log"; }
c_nolive() {
    echo '[{"id":"n1","base":"qwen3.5-9b","live":false}]' > "$tmp/body.json"; : > "$tmp/hook.log"
    run "$hub" "$hub/hook"; local s=$?
    [ $s -eq 1 ] && [ "$(hooks)" = 1 ] && grep -q '"text"' "$tmp/hook.log" \
        && grep -q 'no live node' "$tmp/hook.log"
}
c_badkey() {
    echo '[{"id":"n1","live":true}]' > "$tmp/body.json"; : > "$tmp/hook.log"
    run "$hub" "$hub/hook" wrongkey; local s=$?
    [ $s -eq 1 ] || return 1
    grep -Eqi '401|key' "$tmp/out" || { echo "     printed: $(cat "$tmp/out")"; return 1; }
    grep -Eqi '401|key' "$tmp/hook.log" || { echo "     webhook: $(cat "$tmp/hook.log")"; return 1; }
    ! grep -qi 'unreachable' "$tmp/out" "$tmp/hook.log"
}
c_wrapped() {
    echo '{"nodes":[{"id":"a","live":true}]}' > "$tmp/body.json"; : > "$tmp/hook.log"
    run "$hub" "$hub/hook"; [ $? -eq 0 ] && [ "$(hooks)" = 0 ]
}
c_nohook() { echo '[{"id":"n1","live":false}]' > "$tmp/body.json"; : > "$tmp/hook.log"; run "$hub" ""; [ $? -eq 1 ] && [ "$(hooks)" = 0 ]; }
check "HC1 live node exits 0, no webhook post" c_live
check "HC1 hub down exits 1, reason, webhook post" c_down
check "HC1 no live node exits 1, webhook post with text" c_nolive
check "HC1 401 from the hub exits 1 and says the key was rejected" c_badkey
check "HC1 failure without webhook set exits 1, posts nothing" c_nohook
check "HC1 wrapped {nodes:[...]} form with live node exits 0" c_wrapped
[ "$fail" -eq 0 ] || { echo "test_health: FAILED" >&2; exit 1; }
echo "test_health: all passed"
