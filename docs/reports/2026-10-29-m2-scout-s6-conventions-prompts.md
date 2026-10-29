# M2 scout S6: conventions, data and the prompt path, 2026-10-29

> Last updated: 2026-10-29

Read-only scout (`claude-haiku-5-5`) at `4884bc9`, written to file by the
orchestrator. The orchestrator re-read the A1 prompt code and the node's
chat path. [I] marks an inference. Frozen record.

## 1. Conventions for a Go module

| Fact | Citation |
|---|---|
| Go 1.27.1 installed; no Go code, `go.mod` or `hub/` yet | live `go version`, `find` |
| `.gitignore` already ignores `/hub/bin/` | `.gitignore:7-8` |
| The tripwire exists for Swift only: zero tests or any skip fails | `scripts/test-node.sh:47-58` |
| The Makefile has one target, `docs-check` | `Makefile:1-4` |
| A build or test change updates `docs/developer/`; a user-visible change adds a `changelog.d/` fragment | `docs/AGENTS.md:84-94` |

## 2. Banking77 data

| Fact | Citation |
|---|---|
| `demo/banking77/prepare.py` writes `train.jsonl` (2,000), `heldout.jsonl` (500), `labels.json` (77), `manifest.json` to `~/.uli/data/banking77` | `demo/banking77/prepare.py:19-22`, `:112-126` |
| Rows: `text`, `label`, `label_id`, `source_row` | `prepare.py:81-87` |
| The trainer takes prompt and completion strings, not JSONL | `node/Sources/ULINode/Contract.swift:69-74` |

## 3. A1's prompts

The adapter's training and grading prompt is the chat template over a
system message holding only the instruction and a user message holding the
query, with thinking off (`node/Sources/uli-bench/Support.swift:139-159`).
The completion is the label plus `<|im_end|>` (`:163-169`). The base gets the
label list in its system message (`:147-149`). The grader decodes, keeps the
first line, trims, and compares exactly (`Support.swift:180-184`;
`node/Sources/uli-bench/A1.swift:45-46`). Generation stops at `<|im_end|>`,
with `maxTokens` the longest label plus 4 (`Support.swift:171-178`).

## 4. The node's chat path

`/v1/chat/completions` renders `messages` with the same tokenizer's chat
template and thinking off (`node/Sources/uli-node/NodeEngine.swift:141`,
`:195-202`). A client that sends the A1 instruction as the system message
and the query as the user message therefore gets the prompt the adapter was
trained on [I: same template call, not run]. Three differences remain: a
client that merges instruction and query into one user message gets a
different prompt; the HTTP path returns raw text, so a grader must apply
A1's first-line rule; and `max_tokens` defaults to 256
(`NodeEngine.swift:143`).

## Not found

1. `demo/e2e.sh`, a Go tripwire, or any hub directory under `~/.uli/`.
2. A run comparing HTTP tokens with the trainer's tokens.
