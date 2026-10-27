# How uli's documentation is organised

> Last updated: 2026-10-27

Rules for anyone, human or agent, who writes or checks a file under `docs/`.
The code is the source of truth; a doc that disagrees with it is a bug in the
doc. The layout follows the one Layr-Labs/d-inference uses for its docs: page
types from the Diátaxis compass plus record types, written here in uli's own
words.

## 1. Page types

Every page has exactly one type, set by its directory.

| Directory | Type | Reader's question | Form |
|---|---|---|---|
| `developer/` | how-to | How do I do X? | Prerequisites, numbered steps, verify, troubleshooting |
| `operations/` | runbook | How do I change shared state safely? | When to use, prerequisites, steps, verification, rollback |
| `reference/` | reference | What exactly is X? | Tables; every row cites code |
| `architecture/` | explanation | How and why does X work? | Context, mechanism, invariants, failure modes, code map |
| `design/` | design record | What was decided about X, and is it built? | Status line, then a frozen body |
| `specs/` | spec | What will be built, and how is it judged done? | Objective, non-goals, design, acceptance tests, kill criteria, pre-mortem |
| `reports/` | dated record | What did we measure or find on date D? | Frozen once landed |
| `assets/` | diagrams, CSVs, images | n/a | n/a |

Audience directories (for example `node/` for node operators) are created with
their first how-to page.

## 2. Principles

1. One mode per page. Split a page that both instructs and explains.
2. Every page stands alone. The first three lines say what it is and who it
   is for; it links to its neighbours instead of assuming them.
3. Conclusion first. Details come after the answer.
4. Names predict content. File names, headings and link text are precise
   enough for a reader running `grep` to land on the right page first time.
5. One home per fact. State a fact once, in the page whose type owns it, and
   link to it everywhere else. Measured numbers live in `reports/`.
6. Tables beat prose for anything with more than two attributes.
7. Write for agents too: exact identifiers, file paths and symbol names in
   backticks, every fact in text and never only in an image.

## 3. Skeletons

Every page starts with `# Title`, the freshness stamp on line 3, and a lede of
one to three sentences.

| Type | Sections in order |
|---|---|
| how-to | Prerequisites, Steps, Verify, Troubleshooting (optional), Related |
| runbook | When to use, Prerequisites, Steps, Verification, Rollback, Related |
| reference | Tables, each with a one-sentence lede |
| explanation | Context, Mechanism (Mermaid when there is flow or state), Invariants (numbered, each citing the enforcing code), Failure modes, Code map, Related |
| design record | `Status: Proposed`, `In progress`, `Implemented (<version or SHA>)`, `Superseded by <link>` or `Abandoned`, with a date. Body frozen apart from the status line |
| spec | Status line as for design records, then the spec sections |
| report | Frozen; the stamp is the report's own date |

## 4. Freshness stamp

Line 3 of every doc is `> Last updated: YYYY-MM-DD`: the day its content was
last written or re-verified against the code. A stamp older than the code it
cites makes the page suspect until re-verified.

## 5. Citing code

1. Cite a path plus a symbol, such as `node/Sources/ULINode/Contract.swift`
   (`Scheduler.submit`). No line numbers outside `reports/`, where they refer to
   a named commit.
2. Quote constants and defaults exactly as the code spells them.
3. A claim that cannot be tied to code is a design intention (put it in
   `design/` or `specs/`) or an inference (mark it `[INFERENCE]`).

## 6. Checks

`make docs-check` runs `scripts/docs-check.py`. It fails on:

1. a missing freshness stamp in the first 12 lines,
2. a relative link to a missing file,
3. an orphan page that no other doc links to,
4. an inline-code repo path that does not exist, except in `reports/`,
   `design/`, `specs/`, `TASKS.md` and `JOURNAL.md`, which may name planned or
   historical paths.

## 7. When code changes, these docs move in the same commit

| Code change | Docs |
|---|---|
| Scheduler, trainer, preemption, adapter layer | `architecture/` page for the mechanism |
| Adapter file format or cache | `reference/` adapter format page |
| Hub HTTP API or node protocol | `reference/` API pages |
| Upstream engine patch | `patches/<upstream>/README.md` and the architecture page |
| Build or test process | `developer/` guides |
| A new measured number | a new `reports/` page; other pages link to it |
| Anything user-visible | one `changelog.d/<topic>.md` fragment |

## 8. Pull requests

Every PR body carries a Mermaid before-and-after diagram, Before first:

```mermaid
flowchart TB
  subgraph Before
    A1[request] --> B1[old path]
  end
  subgraph After
    A2[request] --> B2[new path]
  end
  Before ~~~ After
```

## 9. Voice

Plain, declarative, present tense. Say what the code does and what it refuses.
Prefer a number to an adjective and a citation to a description.
