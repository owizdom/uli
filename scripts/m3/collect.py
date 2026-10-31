#!/opt/homebrew/bin/python3.11
"""Send the 20 M3-A2 requests to one running server and record the answers.

usage: collect.py BASE_URL MODEL OUT.json [--data heldout.chat.jsonl] [--no-logprobs]

--no-logprobs accepts answers without logprobs (uli-node, for P1 only).

Requests go one at a time, temperature 0, max_tokens 64, logprobs true, the
user message alone. M3_API_KEY, if set, is sent as a bearer token. Any HTTP error
or missing field exits 1. The caller starts and stops the server.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3lib


def main(argv):
    args = argv[1:]
    data = m3lib.DEFAULT_DATA
    require_logprobs = "--no-logprobs" not in args
    args = [a for a in args if a != "--no-logprobs"]
    if "--data" in args:
        i = args.index("--data")
        data = Path(args[i + 1])
        del args[i:i + 2]
    if len(args) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    url, model, out = args
    try:
        rows = m3lib.collect(url, model, m3lib.load_prompts(data), require_logprobs=require_logprobs)
    except (ValueError, OSError) as error:
        print(f"collect: FAIL: {error}", file=sys.stderr)
        return 1
    Path(out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"collect: wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
