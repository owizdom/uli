# Design 0009: alpha usage metrics

> Last updated: 2026-11-02

Status: Proposed 2026-11-02, awaiting Wisdom Okechukwu.

The private alpha needs numbers that describe real use, for the weekly update, the roadmap's cohort exit and the call with Darkbloom: how many testers are active, how many jobs they ran, how long training took, how much better their models are than the base, and how many requests and tokens their models served. Today the hub keeps job records only, so none of the serving side is measured.

## 1. Objective

The hub records, per tester, every job and every chat request as counts and timings, never as content. `uli stats` turns those records into a report for any date range, per tester and in total, as a table, JSON or CSV.

## 2. Non-goals

- Storing any content: no dataset rows, prompts, answers, labels or keys.
- Training tokens. The node reports examples trained, not tokens; adding tokens is a node change for later.
- Node utilisation over time (idle against busy). Training hours come from job times.
- A dashboard or an HTTP endpoint. The report is read on the host from files.
- Metrics from outside the hub, such as the sign-up form.

## 3. Decisions

| # | Decision |
|---|---|
| D1 | The hub appends one JSON line per event to `metrics/YYYY-MM-DD.jsonl` in its directory, by UTC day, with file mode 0600. Lines are never rewritten |
| D2 | Events: `job_created` (tester, job, base, rows, labels, bytes, epochs), `job_started` (the first assignment to a node), `job_ended` (outcome, updates, examples trained, epochs, error code), `eval_recorded` (job, adapter or base, correct, total) and `chat` (tester, base or adapter, the adapter's job, node, status, stream or not, prompt tokens, completion tokens, milliseconds to the first byte and in total). Every event has a time and the tester; the operator is an empty tester |
| D3 | Token counts come from the node's `usage` field: the JSON body when the request does not stream, the final `usage` chunk when the client asked for it on a stream. Otherwise both counts are `null`, never 0. The response the client receives is unchanged, byte for byte |
| D4 | Recording never fails a request. A metrics write error is logged once per minute and the request goes on |
| D5 | `uli stats --dir DIR [--from DATE] [--to DATE] [--format table\|json\|csv] [--daily]` reports, per tester and in total: active testers, jobs by outcome, examples trained, training hours, median queue wait, latest adapter and base accuracy per job, chat requests to base and to adapters, failed requests, prompt and completion tokens (with the count of requests whose tokens are unknown), and p50 and p95 time to first byte |
| D6 | The data terms (`docs/tester/terms.md` and the site's data page) gain one line: usage counts and timings are recorded, never content |

## 4. Acceptance tests

| Test | Pass when |
|---|---|
| MX1 | A job created, assigned and ended through the API writes `job_created`, `job_started` and `job_ended` with the tester, the counts and the outcome |
| MX2 | A non-streaming chat writes a `chat` event with the node's prompt and completion tokens, the tester, base or adapter, and the status |
| MX3 | A streaming chat with `include_usage` records its tokens; one without records `null` tokens; in both, the client receives exactly the node's bytes |
| MX4 | Marker strings placed in dataset rows, prompts and answers, and every key, appear in no metrics file |
| MX5 | Recording an eval writes `eval_recorded` with side, correct and total |
| MX6 | `uli stats` on a fixture directory gives the exact totals per tester and in total, in table, JSON and CSV, and honours `--from`, `--to` and `--daily` |
| MX7 | Files are per UTC day with mode 0600, and earlier lines are unchanged after later events |
| MX8 | With the metrics directory unwritable, chats and job routes still answer as before |
| MX9 | Every existing hub test passes unchanged |

## 5. Pre-mortem

It is the week of the Darkbloom call and the numbers cannot be used. Why:

1. Tokens are missing for most requests. Mitigation: the CLI, the MCP tools and eval send non-streaming requests, so their tokens are exact; MX3 makes unknown tokens visible instead of silently zero.
2. A tester's prompt ended up in a metrics file. Mitigation: MX4 checks every file for planted markers.
3. The numbers disagree with the job records. Mitigation: MX1 and MX6 derive both from the same API calls.
4. Recording slowed or broke chats. Mitigation: D4 and MX8.

## 6. Tracks

| Track | Scope | Owned files |
|---|---|---|
| T27 | Failing tests MX1 to MX8 | new `hub/api/metrics_test.go`, new `hub/cli/stats_test.go`, new `hub/cli/testdata/metrics/` |
| F41 | The event log and the capture in the job routes and the chat proxy | new `hub/api/metrics.go`, `hub/api/api.go`, `hub/api/jobs.go`, `hub/api/nodes.go` |
| F42 | `uli stats` | new `hub/cli/stats.go`, `hub/cli/cli.go` |
| K5 | Docs and the terms line | `docs/reference/hub-api.md`, `docs/developer/hub-and-cli.md`, `docs/tester/terms.md`, a changelog fragment; the site's data page in `uli-web` |

Order: T27, then F41 and F42 in one context, then K5, then one review.

## 7. Rollout, rollback, removal

Metrics start when the new hub starts; older days have none. Removing them is deleting `metrics/` and the recording calls; the API and the job records do not depend on them.
