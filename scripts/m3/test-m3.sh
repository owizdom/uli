#!/bin/bash
# Offline unit tests of the M3 black-box comparisons (test_m3.py) and of the M3-A3..A7 pass rules
# (test_e2e_checks.py). No provider, no model.
# Fails if either file ran zero tests or any test was skipped (the repo tripwire).
# Usage: scripts/m3/test-m3.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=/opt/homebrew/bin/python3.11
for file in test_m3.py test_e2e_checks.py; do
    out=$("$py" -I "$here/$file" -v 2>&1); status=$?
    printf '%s\n' "$out"
    [ "$status" -eq 0 ] || exit "$status"
    ran=$(printf '%s\n' "$out" | sed -n 's/^Ran \([0-9]*\) test.*/\1/p')
    if [ -z "$ran" ] || [ "$ran" -eq 0 ]; then echo "test-m3: zero tests ran in $file" >&2; exit 1; fi
    if printf '%s\n' "$out" | grep -Eq '(skipped=|OK \(skipped)'; then echo "test-m3: a test was skipped in $file" >&2; exit 1; fi
done
exit 0
