#!/opt/homebrew/bin/python3.11
"""M3-A3, A4, A5 and A7 pass rules (design 0006 section 10.13).

usage:
  check_e2e.py a3 JOB.json PROVIDER.log
  check_e2e.py a4 TTFT_NO_TRAIN.json TTFT_TRAIN.json
  check_e2e.py a5 ACCURACY ARM1.json BASE_ROWS.json PROVIDER.log
  check_e2e.py a7 JOBS_DIR QUERIES.txt NODE_DIR [PROVIDER.log]
  check_e2e.py a6 MEMSIZE HEADROOM A3 A4 A5   (HEADROOM "-" when unset; A3..A5 "pass" or "fail")

Exit 0 on pass, 1 on fail, 2 on a usage error. Hub job fields are those of
hub/jobs/jobs.go: state, progress.updates, totals.updates, losses.
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m3lib

A4_ROWS = 120
A4_MAX_DELTA = 0.25
A5_LOW, A5_HIGH = 87, 93
A7_QUERIES = 20
A7_MIN_CHARS = 30
A6_MIN_MEMORY = 24 * 1024 ** 3


def p99(values):
    """Nearest-rank 99th percentile."""
    if not values:
        raise ValueError("p99 of no values")
    ordered = sorted(values)
    return ordered[math.ceil(0.99 * len(ordered)) - 1]


def compare_a3(job, provider_log):
    errors = []
    if job.get("state") != "succeeded":
        errors.append(f"job state is {job.get('state')!r}, not 'succeeded'")
    progress = (job.get("progress") or {}).get("updates")
    total = (job.get("totals") or {}).get("updates")
    if progress is None or total is None or progress != total:
        errors.append(f"progress.updates {progress} differs from totals.updates {total}")
    losses = job.get("losses")
    if not isinstance(losses, list) or len(losses) != total:
        got = len(losses) if isinstance(losses, list) else losses
        errors.append(f"losses has {got} entries, totals.updates is {total}")
    if "unhealthy" in provider_log.lower():
        errors.append("provider log holds a line matching 'unhealthy'")
    return errors


def _arm_errors(label, rows):
    if not isinstance(rows, list) or len(rows) != A4_ROWS:
        got = len(rows) if isinstance(rows, list) else "not a list"
        return [f"{label}: expected {A4_ROWS} rows, got {got}"]
    errors = []
    for index, row in enumerate(rows):
        ttft = row.get("ttft")
        if row.get("status") != 200:
            errors.append(f"{label} row {index}: status {row.get('status')}, not 200")
        elif isinstance(ttft, bool) or not isinstance(ttft, (int, float)):
            errors.append(f"{label} row {index}: no time to first token")
    return errors


def compare_a4(no_train, train):
    errors = _arm_errors("no-train arm", no_train) + _arm_errors("train arm", train)
    if errors:
        return errors
    base, loaded = p99([r["ttft"] for r in no_train]), p99([r["ttft"] for r in train])
    if loaded - base > A4_MAX_DELTA:
        errors.append(f"p99 time to first token rose {loaded - base:.4f} s "
                      f"({base:.4f} to {loaded:.4f}), limit {A4_MAX_DELTA} s")
    return errors


def compare_a5(accuracy, base_errors):
    errors = []
    if not (A5_LOW <= accuracy <= A5_HIGH):
        errors.append(f"adapter accuracy {accuracy} is outside [{A5_LOW}, {A5_HIGH}]")
    errors += [f"base rows against exit-form arm 1: {e}" for e in base_errors]
    return errors


def compare_a7(jobs_dir_entries, queries, files):
    errors = []
    if jobs_dir_entries:
        errors.append(f"ULI_JOBS_DIR is not empty: {sorted(jobs_dir_entries)}")
    long_queries = [q for q in queries if len(q) >= A7_MIN_CHARS]
    if len(long_queries) < A7_QUERIES:
        errors.append(f"only {len(long_queries)} training queries of {A7_MIN_CHARS}+ characters, need {A7_QUERIES}")
    for name in sorted(files):
        if any(q in files[name] for q in long_queries):
            errors.append(f"a training query appears in {name}")
    return errors


def compare_a6(memsize_bytes, headroom_env, a3_ok, a4_ok, a5_ok):
    errors = []
    if memsize_bytes < A6_MIN_MEMORY:
        errors.append(f"machine has {memsize_bytes} bytes, below the 24 GiB ({A6_MIN_MEMORY}) the criterion names")
    if headroom_env:
        errors.append("DARKBLOOM_ULI_ZERO_LOAD_HEADROOM was set in the script's environment")
    for name, ok in (("M3-A3", a3_ok), ("M3-A4", a4_ok), ("M3-A5", a5_ok)):
        if not ok:
            errors.append(f"{name} did not pass in this run")
    return errors


def _read_tree(root):
    files = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file():
            files[str(path.relative_to(root))] = path.read_text(encoding="utf-8", errors="replace")
    return files


def main(argv):
    args = argv[1:]
    try:
        if len(args) == 3 and args[0] == "a3":
            job = json.loads(Path(args[1]).read_text(encoding="utf-8"))
            log = Path(args[2]).read_text(encoding="utf-8", errors="replace")
            return m3lib.report("M3-A3", compare_a3(job, log))
        if len(args) == 3 and args[0] == "a4":
            return m3lib.report("M3-A4", compare_a4(m3lib.load_rows(args[1]), m3lib.load_rows(args[2])))
        if len(args) == 5 and args[0] == "a5":
            accuracy = float(args[1])
            log = Path(args[4]).read_text(encoding="utf-8", errors="replace")
            base_errors = m3lib.compare_a2(m3lib.load_rows(args[2]), m3lib.load_rows(args[3]), log)
            return m3lib.report("M3-A5", compare_a5(accuracy, base_errors))
        if len(args) in (4, 5) and args[0] == "a7":
            entries = [p.name for p in Path(args[1]).iterdir()]
            queries = Path(args[2]).read_text(encoding="utf-8").splitlines()
            files = _read_tree(args[3])
            if len(args) == 5:
                files["provider log"] = Path(args[4]).read_text(encoding="utf-8", errors="replace")
            return m3lib.report("M3-A7", compare_a7(entries, queries, files))
        if len(args) == 6 and args[0] == "a6":
            flags = []
            for word in args[3:6]:
                if word not in ("pass", "fail"):
                    raise ValueError(f"expected 'pass' or 'fail', got {word!r}")
                flags.append(word == "pass")
            headroom = None if args[2] == "-" else args[2]
            return m3lib.report("M3-A6", compare_a6(int(args[1]), headroom, *flags))
    except (OSError, ValueError) as error:
        return m3lib.report(f"M3-{args[0].upper()}", [str(error)])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
