#!/opt/homebrew/bin/python3.11
"""P1, prompt parity: usage.prompt_tokens equal for all 20 requests.

usage: check_p1.py NODE.json PROVIDER.json

NODE.json is collect.py output against uli-node on its aee6ebb6 build,
PROVIDER.json against the patched provider, one server at a time. A difference
stops M3-A3 until it is explained.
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
        node, provider = m3lib.load_rows(argv[1]), m3lib.load_rows(argv[2])
    except (OSError, ValueError) as error:
        return m3lib.report("P1", [str(error)])
    return m3lib.report("P1", m3lib.compare_p1(node, provider))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
