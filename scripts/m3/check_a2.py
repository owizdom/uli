#!/opt/homebrew/bin/python3.11
"""M3-A2: token equality between two provider arms at temperature 0.

usage: check_a2.py ARM1.json ARM2.json ARM2_STDERR.txt

Both forms use this comparison; the arms differ. 16 GB form: the patched build
with the research flag unset (arm 1) and set (arm 2), mtp_mode off,
DARKBLOOM_ULI_ZERO_LOAD_HEADROOM=1. Exit form: unpatched (arm 1) against
patched with the flag (arm 2). Record each arm with collect.py using model
<base>. Pass: arm 2's standard error holds "uli-research: attached" and all 20
rows have identical message.content and logprobs token lists.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3lib


def main(argv):
    if len(argv) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        arm1, arm2 = m3lib.load_rows(argv[1]), m3lib.load_rows(argv[2])
        stderr = Path(argv[3]).read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError) as error:
        return m3lib.report("M3-A2", [str(error)])
    return m3lib.report("M3-A2", m3lib.compare_a2(arm1, arm2, stderr))


if __name__ == "__main__":
    sys.exit(main(sys.argv))
