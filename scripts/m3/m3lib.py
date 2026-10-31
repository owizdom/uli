"""Comparison logic for the M3 black-box checks (design 0006 section 10.9.4).

Pure functions: no network, no provider, no model. Each compare function returns
a list of error strings; an empty list means the check passed. Python 3.11.
"""
import json
import os
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ElementTree
from pathlib import Path

RESEARCH_SUITE = "ULIResearchTests"
ATTACHED_MARKER = "uli-research: attached"
ROWS = 20
MAX_TOKENS = 64
DEFAULT_DATA = Path.home() / ".uli" / "data" / "banking77" / "heldout.chat.jsonl"

PASSED, FAILED, SKIPPED = "passed", "failed", "skipped"
_SEVERITY = {PASSED: 0, SKIPPED: 1, FAILED: 2}


# ---------------------------------------------------------------- M3-A1

def parse_xunit_dir(directory):
    """Map test name to outcome over every xUnit report under a directory.

    A name is `classname::name`. A name that appears in several reports keeps its
    worst outcome. Raises ValueError for an unreadable report or a directory with
    no report.
    """
    files = sorted(Path(directory).rglob("*.xml"))
    if not files:
        raise ValueError(f"no xUnit report under {directory}")
    outcomes = {}
    for path in files:
        try:
            root = ElementTree.parse(path).getroot()
        except ElementTree.ParseError as error:
            raise ValueError(f"unreadable xUnit report {path}: {error}") from error
        for case in root.iter("testcase"):
            name = f"{case.get('classname', '')}::{case.get('name', '')}"
            if case.find("failure") is not None or case.find("error") is not None:
                outcome = FAILED
            elif case.find("skipped") is not None:
                outcome = SKIPPED
            else:
                outcome = PASSED
            if name not in outcomes or _SEVERITY[outcome] > _SEVERITY[outcomes[name]]:
                outcomes[name] = outcome
    return outcomes


def suite_of(name):
    """Top-level suite of a test name: the first dotted part of its classname."""
    return name.split("::", 1)[0].split(".", 1)[0]


def compare_a1(unpatched, patched):
    errors = []
    for label, run in (("unpatched", unpatched), ("patched", patched)):
        if not run:
            errors.append(f"{label} run executed 0 tests")
        skipped = sorted(n for n, o in run.items() if o == SKIPPED)
        if skipped:
            errors.append(f"{label} run skipped {len(skipped)} test(s), first {skipped[0]}")
    for name in sorted(unpatched):
        if name not in patched:
            errors.append(f"missing from patched run: {name}")
        elif patched[name] != unpatched[name]:
            errors.append(f"outcome differs for {name}: unpatched {unpatched[name]}, patched {patched[name]}")
    extra = sorted(set(patched) - set(unpatched))
    if not extra and patched:
        errors.append(f"patched run has no test beyond the unpatched run; expected the {RESEARCH_SUITE} suite")
    for name in extra:
        if suite_of(name) != RESEARCH_SUITE:
            errors.append(f"test only in patched run and outside {RESEARCH_SUITE}: {name}")
        elif patched[name] != PASSED:
            errors.append(f"{RESEARCH_SUITE} test did not pass: {name} is {patched[name]}")
    return errors


# ------------------------------------------------- chat recordings (A2, L2, P1)

def extract_row(response, require_logprobs=True):
    """Pull the compared fields out of one /v1/chat/completions body.

    Returns {"content", "tokens", "prompt_tokens"}. Raises ValueError on any
    missing or mistyped field. With require_logprobs false, absent logprobs give
    an empty token list: uli-node does not return them, and P1 compares
    prompt_tokens only.
    """
    try:
        choice = response["choices"][0]
        content = choice["message"]["content"]
        if require_logprobs or choice.get("logprobs") is not None:
            entries = choice["logprobs"]["content"]
        else:
            entries = []
        tokens = [entry["token"] for entry in entries]
        prompt_tokens = response["usage"]["prompt_tokens"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError(f"response lacks a required field: {error!r}") from error
    if not isinstance(content, str):
        raise ValueError("message.content is not a string")
    if not all(isinstance(t, str) for t in tokens):
        raise ValueError("a logprobs token is not a string")
    if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int):
        raise ValueError("usage.prompt_tokens is not an integer")
    return {"content": content, "tokens": tokens, "prompt_tokens": prompt_tokens}


def _validate_rows(label, rows, count):
    errors = []
    if not isinstance(rows, list) or len(rows) != count:
        got = len(rows) if isinstance(rows, list) else "not a list"
        return [f"{label}: expected {count} rows, got {got}"]
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not {"content", "tokens", "prompt_tokens"} <= row.keys():
            errors.append(f"{label} row {index}: missing field")
    return errors


def compare_a2(arm1, arm2, arm2_stderr, count=ROWS):
    """Token equality between two arms; arm 2 must have attached the research host."""
    errors = []
    if ATTACHED_MARKER not in arm2_stderr:
        errors.append(f"arm 2 standard error lacks '{ATTACHED_MARKER}'")
    errors += _validate_rows("arm 1", arm1, count) + _validate_rows("arm 2", arm2, count)
    if errors:
        return errors
    for index, (a, b) in enumerate(zip(arm1, arm2)):
        if a["content"] != b["content"]:
            errors.append(f"row {index}: message.content differs: {a['content']!r} vs {b['content']!r}")
        if a["tokens"] != b["tokens"]:
            errors.append(f"row {index}: logprobs tokens differ: {a['tokens']!r} vs {b['tokens']!r}")
    return errors


def l2_differing(adapter_rows, base_rows, count=ROWS):
    """Return (errors, number of rows whose answers differ). Pass needs >= 1."""
    errors = _validate_rows("adapter", adapter_rows, count) + _validate_rows("base", base_rows, count)
    if errors:
        return errors, 0
    differing = sum(1 for a, b in zip(adapter_rows, base_rows) if a["content"] != b["content"])
    if differing < 1:
        errors.append("L2: 0 of %d answers differ between <base>:<adapter> and <base>" % count)
    return errors, differing


def compare_p1(node_rows, provider_rows, count=ROWS):
    errors = _validate_rows("uli-node", node_rows, count) + _validate_rows("provider", provider_rows, count)
    if errors:
        return errors
    for index, (a, b) in enumerate(zip(node_rows, provider_rows)):
        if a["prompt_tokens"] != b["prompt_tokens"]:
            errors.append(f"row {index}: usage.prompt_tokens differs: uli-node {a['prompt_tokens']}, provider {b['prompt_tokens']}")
    return errors


# --------------------------------------------------------------- live collection

def load_prompts(path=DEFAULT_DATA, count=ROWS):
    """The first `count` rows' user message alone, as `uli eval` sends it without --system-file."""
    prompts = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            users = [m["content"] for m in json.loads(line)["messages"] if m["role"] == "user"]
            if len(users) != 1:
                raise ValueError(f"row {len(prompts)} has {len(users)} user messages")
            prompts.append(users[0])
            if len(prompts) == count:
                return prompts
    raise ValueError(f"{path} has fewer than {count} rows")


def request_body(model, prompt):
    # Thinking off, as uli trains; a provider defaults Qwen3.5 to thinking (design 0006 10.13).
    return {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": MAX_TOKENS, "logprobs": True, "stream": False,
            "enable_thinking": False}


def collect(base_url, model, prompts, timeout=600, opener=urllib.request.urlopen, require_logprobs=True):
    """Send the prompts one at a time; any HTTP error or missing field raises."""
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("M3_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    rows = []
    for index, prompt in enumerate(prompts):
        request = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions",
                                         data=json.dumps(request_body(model, prompt)).encode(),
                                         headers=headers, method="POST")
        try:
            with opener(request, timeout=timeout) as response:
                body = json.load(response)
        except urllib.error.HTTPError as error:
            raise ValueError(f"row {index}: HTTP {error.code}") from error
        except (urllib.error.URLError, OSError) as error:
            raise ValueError(f"row {index}: {error}") from error
        try:
            rows.append(extract_row(body, require_logprobs))
        except ValueError as error:
            raise ValueError(f"row {index}: {error}") from error
    return rows


def load_rows(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def report(name, errors, extra=""):
    if errors:
        for line in errors:
            print(f"{name}: FAIL: {line}", file=sys.stderr)
        print(f"{name}: FAIL ({len(errors)} problem(s))")
        return 1
    print(f"{name}: PASS{(' ' + extra) if extra else ''}")
    return 0
