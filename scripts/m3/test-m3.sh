#!/bin/bash
# Offline unit tests of the M3 black-box comparisons. No provider, no model.
# Fails if zero tests ran or any test was skipped (the repo tripwire).
# Usage: scripts/m3/test-m3.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=/opt/homebrew/bin/python3.11
out=$("$py" -I "$here/test_m3.py" -v 2>&1); status=$?
printf '%s\n' "$out"
[ "$status" -eq 0 ] || exit "$status"
ran=$(printf '%s\n' "$out" | sed -n 's/^Ran \([0-9]*\) test.*/\1/p')
if [ -z "$ran" ] || [ "$ran" -eq 0 ]; then echo "test-m3: zero tests ran" >&2; exit 1; fi
if printf '%s\n' "$out" | grep -Eq '(skipped=|OK \(skipped)'; then echo "test-m3: a test was skipped" >&2; exit 1; fi
exit 0
