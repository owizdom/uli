#!/bin/bash
# Build the hub's uli CLI for darwin/arm64 and write its SHA-256.
# Usage: scripts/release/build.sh OUT_DIR
# Writes OUT_DIR/uli-darwin-arm64 and OUT_DIR/uli-darwin-arm64.sha256 (hex digest).
set -euo pipefail
out=${1:?usage: build.sh OUT_DIR}
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
(cd "$root/hub" && GOOS=darwin GOARCH=arm64 go build -o "$out/uli-darwin-arm64" ./cmd/uli)
shasum -a 256 "$out/uli-darwin-arm64" | awk '{print $1}' > "$out/uli-darwin-arm64.sha256"
echo "built $out/uli-darwin-arm64"
