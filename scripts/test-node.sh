#!/bin/bash
# Build and run the node tests with the repo tripwire: the run fails if zero
# tests ran or any test was skipped.
#
# SwiftPM compiles no Metal kernels, so vendor/mlx.metallib is copied into every
# test bundle before the tests run (run scripts/bootstrap.sh first).
#
# Usage: scripts/test-node.sh [swift test arguments, for example --filter NAME]

set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
node="$root/node"
metallib="$root/vendor/mlx.metallib"

if [ ! -f "$metallib" ]; then
    echo "test-node: $metallib is missing; run scripts/bootstrap.sh" >&2
    exit 1
fi

cd "$node" || exit 1
swift build --build-tests || exit 1

bundles=0
while IFS= read -r macos; do
    cp "$metallib" "$macos/mlx.metallib"
    bundles=$((bundles + 1))
done < <(find "$node/.build" -type d -path '*.xctest/Contents/MacOS' 2>/dev/null)
if [ "$bundles" -eq 0 ]; then
    echo "test-node: no .xctest bundle found under node/.build" >&2
    exit 1
fi

log=$(mktemp -t uli-test-node)
trap 'rm -f "$log"' EXIT

swift test --skip-build --no-parallel "$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}

# Swift Testing summary: "Test run with N tests in M suites passed|failed".
# XCTest summary: "Executed N tests, with K failures".
swift_testing=$(grep -E 'Test run with [0-9]+ tests?' "$log" | tail -1 | sed -E 's/.*Test run with ([0-9]+) tests?.*/\1/')
xctest=$(grep -E '^[[:space:]]*Executed [0-9]+ tests?' "$log" | tail -1 | sed -E 's/.*Executed ([0-9]+) tests?.*/\1/')
ran=$(( ${swift_testing:-0} + ${xctest:-0} ))

# Swift Testing and XCTest both print the word "skipped" for a skipped test.
skipped=$(grep -ciE '(^|[^a-z])skipped([^a-z]|$)' "$log")

echo "test-node: tests run: $ran, skipped lines: $skipped, swift test exit: $status"

if [ "$ran" -eq 0 ]; then
    echo "test-node: FAIL, zero tests ran" >&2
    exit 1
fi
if [ "$skipped" -ne 0 ]; then
    echo "test-node: FAIL, a test was skipped" >&2
    exit 1
fi
exit "$status"
