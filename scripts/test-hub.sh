#!/bin/bash
# Vet and run the hub tests with the repo tripwire: the run fails if zero
# tests ran or any test was skipped. A package without tests emits a skip
# event with no test name, so every package needs a test.
#
# Usage: scripts/test-hub.sh [go test arguments]

set -uo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root/hub" || exit 1

go vet ./... || exit 1

log=$(mktemp -t uli-test-hub)
trap 'rm -f "$log"' EXIT

go test -json -count=1 "$@" ./... > "$log"
status=$?

# Failing output goes to the terminal as plain text.
grep -E '"Action":"output"' "$log" \
    | sed -E 's/.*"Output":"(.*)"\}$/\1/' \
    | sed -e 's/\\n/\n/g' -e 's/\\t/\t/g' -e 's/\\"/"/g' \
    | grep -E '^(--- FAIL|FAIL|panic|\s+.*_test\.go:)' >&2

ran=$(grep -cE '"Action":"pass".*"Test":' "$log")
failed=$(grep -cE '"Action":"fail".*"Test":' "$log")
skipped=$(grep -cE '"Action":"skip"' "$log")

echo "test-hub: tests passed: $ran, failed: $failed, skip events: $skipped, go test exit: $status"

if [ "$((ran + failed))" -eq 0 ]; then
    echo "test-hub: FAIL, zero tests ran" >&2
    exit 1
fi
if [ "$skipped" -ne 0 ]; then
    echo "test-hub: FAIL, a test or package was skipped" >&2
    exit 1
fi
exit "$status"
