#!/opt/homebrew/bin/python3.11
"""L2: an adapter changes at least 1 of 20 answers.

usage: check_l2.py ADAPTER.json BASE.json

ADAPTER.json is collect.py output for model <base>:<adapter>, BASE.json for
<base>, on the patched build with the research flag on, no hub, and M2's
Banking77 adapter copied into ULI_ADAPTERS_DIR. Prints the differing count.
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
        adapter, base = m3lib.load_rows(argv[1]), m3lib.load_rows(argv[2])
    except (OSError, ValueError) as error:
        return m3lib.report("L2", [str(error)])
    errors, differing = m3lib.l2_differing(adapter, base)
    print(f"L2: {differing} of {m3lib.ROWS} answers differ")
    return m3lib.report("L2", errors, f"({differing} of {m3lib.ROWS} differ)")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
