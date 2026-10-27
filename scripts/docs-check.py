#!/usr/bin/env python3
"""Check uli's docs: freshness stamps, relative links, orphans, cited paths.

Rules are in docs/AGENTS.md section 6. Exits non-zero on any failure.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
STAMP = re.compile(r"^> Last updated: \d{4}-\d{2}-\d{2}$")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
CODE = re.compile(r"`([^`\s]+)`")
# Pages (by directory or file name) that may name planned or historical paths.
PATH_EXEMPT = {"reports", "design", "specs", "TASKS.md", "JOURNAL.md"}


def top_level_dirs():
    return {p.name for p in ROOT.iterdir() if p.is_dir() and not p.name.startswith(".")}


def link_target(page, href):
    href = href.split("#", 1)[0]
    if not href or re.match(r"^[a-z]+:", href):
        return None
    return (page.parent / href).resolve()


def main():
    pages = sorted(DOCS.rglob("*.md"))
    failures = []
    linked = set()
    roots = top_level_dirs()

    for page in pages:
        rel = page.relative_to(ROOT)
        text = page.read_text(encoding="utf-8")
        lines = text.splitlines()

        if not any(STAMP.match(line) for line in lines[:12]):
            failures.append(f"{rel}: no '> Last updated: YYYY-MM-DD' in the first 12 lines")

        for href in LINK.findall(text):
            target = link_target(page, href)
            if target is None:
                continue
            if not target.exists():
                failures.append(f"{rel}: broken link {href}")
            else:
                linked.add(target)

        section = page.relative_to(DOCS).parts[0]
        if section not in PATH_EXEMPT:
            for code in CODE.findall(text):
                if any(c in code for c in "<>*") or "xx" in code:
                    continue  # placeholder or glob, not a citation
                first = code.split("/", 1)[0]
                if "/" in code and first in roots and not (ROOT / code).exists():
                    failures.append(f"{rel}: cited path does not exist: {code}")

    # The repository README also counts as a linking page.
    readme = ROOT / "README.md"
    for href in LINK.findall(readme.read_text(encoding="utf-8")):
        target = link_target(readme, href)
        if target is not None and target.exists():
            linked.add(target)

    for page in pages:
        if page == DOCS / "README.md":
            continue
        if page.resolve() not in linked:
            failures.append(f"{page.relative_to(ROOT)}: orphan, no doc links to it")

    for failure in failures:
        print(failure)
    print(f"docs-check: {len(pages)} pages, {len(failures)} failures")
    return 1 if failures or not pages else 0


if __name__ == "__main__":
    sys.exit(main())
