#!/opt/homebrew/bin/python3.11
"""Time to first token for M3-A4 (design 0006 section 10.13).

usage: ttft.py run BASE_URL MODEL OUT.json [--data heldout.chat.jsonl] [--count 120] [--interval 5]

`run` starts one streamed request every INTERVAL seconds, each on its own thread,
temperature 0, max_tokens 16, the user message of the next data row (cycling), and
writes a JSON list of {"status", "ttft"} in send order. ttft is seconds from
sending to the first SSE chunk with non-empty delta.content, or null. Status 0
means the request failed before an HTTP status arrived.
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3lib

MAX_TOKENS = 16


def _content_of(line):
    """The non-empty delta.content of one SSE line, or None."""
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        content = json.loads(payload)["choices"][0]["delta"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    return content if isinstance(content, str) and content else None


def ttft_from_events(start, events):
    """Seconds from `start` to the first event line carrying non-empty delta.content, or None.

    events: iterable of (timestamp, line) in arrival order.
    """
    for stamp, line in events:
        if _content_of(line) is not None:
            return stamp - start
    return None


def load_users(path):
    """The user message of every row, in order."""
    prompts = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            users = [m["content"] for m in json.loads(line)["messages"] if m["role"] == "user"]
            if len(users) != 1:
                raise ValueError(f"row {len(prompts)} has {len(users)} user messages")
            prompts.append(users[0])
    if not prompts:
        raise ValueError(f"{path} has no rows")
    return prompts


def request_body(model, prompt):
    # Thinking off, as uli trains; a provider defaults Qwen3.5 to thinking (design 0006 10.13).
    return {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": MAX_TOKENS, "stream": True, "enable_thinking": False}


def one_request(base_url, model, prompt, timeout=600, clock=time.monotonic):
    """Send one streamed request; return {"status", "ttft"}."""
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("M3_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = request_body(model, prompt)
    request = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers, method="POST")
    start = clock()
    status, events = 0, []
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            for raw in response:
                events.append((clock(), raw.decode("utf-8", errors="replace").strip()))
    except urllib.error.HTTPError as error:
        status = error.code
    except (urllib.error.URLError, OSError):
        pass
    return {"status": status, "ttft": ttft_from_events(start, events) if status == 200 else None}


def run(base_url, model, prompts, count=120, interval=5.0, sender=one_request):
    """One request every `interval` seconds on threads; rows come back in send order."""
    rows = [None] * count
    threads = []

    def work(index):
        try:
            rows[index] = sender(base_url, model, prompts[index % len(prompts)])
        except Exception:  # a failed thread is a failed row, never a missing one
            rows[index] = {"status": 0, "ttft": None}

    origin = time.monotonic()
    for index in range(count):
        delay = origin + index * interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        thread = threading.Thread(target=work, args=(index,))
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    return rows


def main(argv):
    args = argv[1:]
    if not args or args[0] != "run":
        print(__doc__, file=sys.stderr)
        return 2
    args = args[1:]
    data, count, interval = m3lib.DEFAULT_DATA, 120, 5.0
    try:
        if "--data" in args:
            i = args.index("--data")
            data = Path(args[i + 1])
            del args[i:i + 2]
        if "--count" in args:
            i = args.index("--count")
            count = int(args[i + 1])
            del args[i:i + 2]
        if "--interval" in args:
            i = args.index("--interval")
            interval = float(args[i + 1])
            del args[i:i + 2]
    except (IndexError, ValueError):
        print(__doc__, file=sys.stderr)
        return 2
    if len(args) != 3 or count < 1 or interval < 0:
        print(__doc__, file=sys.stderr)
        return 2
    url, model, out = args
    try:
        rows = run(url, model, load_users(data), count, interval)
    except (ValueError, OSError) as error:
        print(f"ttft: FAIL: {error}", file=sys.stderr)
        return 1
    Path(out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    bad = sum(1 for r in rows if r["status"] != 200 or r["ttft"] is None)
    print(f"ttft: wrote {len(rows)} rows to {out}, {bad} not usable")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
