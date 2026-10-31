#!/opt/homebrew/bin/python3.11
"""M3-A1: compare two provider test runs by test name.

usage: check_a1.py UNPATCHED_REPORT_DIR PATCHED_REPORT_DIR

Each directory is a PROVIDER_TEST_REPORT_DIR of `make provider-test` with
PROVIDER_TEST_SHARD=1/1. Exit 0 when every unpatched test appears in the
patched run with the same outcome, neither run skipped a test or ran none, and
the extra patched tests are the ULIResearchTests suite, all passing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3lib


def main(argv):
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        unpatched = m3lib.parse_xunit_dir(argv[1])
        patched = m3lib.parse_xunit_dir(argv[2])
    except ValueError as error:
        return m3lib.report("M3-A1", [str(error)])
    return m3lib.report("M3-A1", m3lib.compare_a1(unpatched, patched),
                        f"({len(unpatched)} unpatched, {len(patched)} patched tests)")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
