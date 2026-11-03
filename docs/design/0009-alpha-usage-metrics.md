# Design 0009: alpha usage metrics

> Last updated: 2026-11-03

Status: Approved by Wisdom Okechukwu on 2026-11-02. At approval he named tokens trained as a number the pitch needs, so training tokens moved from the non-goals into D7 and MX10 to MX12. On the same day he chose to run the alpha host as the patched Darkbloom provider, which added D8, MX13 and MX14.

The private alpha needs numbers that describe real use, for the weekly update, the roadmap's cohort exit and the call with Darkbloom: how many testers are active, how many jobs they ran, how long training took, how many tokens they trained on, how much better their models are than the base, and how many requests and tokens their models served. Today the hub keeps job records only, so none of the serving side is measured.

## 1. Objective

The hub records, per tester, every job and every chat request as counts and timings, never as content. `uli stats` turns those records into a report for any date range, per tester and in total, as a table, JSON or CSV.

## 2. Non-goals

- Storing any content: no dataset rows, prompts, answers, labels or keys.
- Node utilisation over time (idle against busy). Training hours come from job times.
- A dashboard or an HTTP endpoint. The report is read on the host from files.
- Metrics from outside the hub, such as the sign-up form.

## 3. Decisions

| # | Decision |
|---|---|
| D1 | The hub appends one JSON line per event to `metrics/YYYY-MM-DD.jsonl` in its directory, by UTC day, with file mode 0600. Lines are never rewritten |
| D2 | Events: `job_created` (tester, job, base, rows, labels, bytes, epochs), `job_started` (the first assignment to a node), `job_ended` (outcome, updates, examples trained, tokens trained, epochs, error code), `eval_recorded` (job, adapter or base, correct, total) and `chat` (tester, base or adapter, the adapter's job, node, status, stream or not, prompt tokens, completion tokens, milliseconds to the first byte and in total). Every event has a time and the tester; the operator is an empty tester |
| D3 | Token counts come from the node's `usage` field: the JSON body when the request does not stream, the final `usage` chunk when the client asked for it on a stream. Otherwise both counts are `null`, never 0. The response the client receives is unchanged, byte for byte |
| D4 | Recording never fails a request. A metrics write error is logged once per minute and the request goes on |
| D5 | `uli stats --dir DIR [--from DATE] [--to DATE] [--format table\|json\|csv] [--daily]` reports, per tester and in total: active testers, jobs by outcome, examples trained, tokens trained, training hours, median queue wait, latest adapter and base accuracy per job (listed per job in JSON; the table and CSV show the accuracy pooled over jobs graded on both sides), chat requests to base and to adapters, failed requests, prompt and completion tokens (with the count of requests whose tokens are unknown), and p50 and p95 time to first byte |
| D7 | Tokens trained are exact: the node adds each micro-step's token count (`MicroStepReport.tokens`) to a running total for the job, keeps that total in every checkpoint so a resumed job continues from it, and reports it in each heartbeat as `tokens` beside `microSteps`. A checkpoint or report without the field counts as 0 tokens so far |
| D8 | Every event that names a node also names its kind: `uli-node` for the standalone node, `darkbloom-provider` for the node hosted inside the patched Darkbloom provider. The node states its kind in each heartbeat as `kind`; a heartbeat without it counts as `uli-node`. `uli stats` splits tokens trained, training hours and chats by node kind, and lists `darkbloom-provider` first as the headline figure |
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
| MX10 | Hub: a node report carrying `tokens` is stored on the job, shown in `GET /v1/jobs/{ref}`, and written in `job_ended`; a report without it is accepted as 0 |
| MX11 | Node: after a job's micro-steps, the reported `tokens` equals the sum of their `MicroStepReport.tokens`, and every checkpoint carries the running total |
| MX12 | Node: a job resumed from a checkpoint continues the total from the checkpoint's `tokens` |
| MX13 | Hub: `job_started`, `job_ended` and `chat` carry `node_kind` from the node's heartbeat, `uli-node` when the heartbeat has none; `uli stats` reports the per-kind split exactly on a fixture |
| MX14 | Node: the standalone node's heartbeat says `uli-node` and the hosted node's says `darkbloom-provider` |

## 5. Pre-mortem

It is the week of the Darkbloom call and the numbers cannot be used. Why:

1. Tokens are missing for most requests. Mitigation: the CLI, the MCP tools and eval send non-streaming requests, so their tokens are exact; MX3 makes unknown tokens visible instead of silently zero.
2. A tester's prompt ended up in a metrics file. Mitigation: MX4 checks every file for planted markers.
3. The numbers disagree with the job records. Mitigation: MX1 and MX6 derive both from the same API calls.
4. Recording slowed or broke chats. Mitigation: D4 and MX8.

## 6. Tracks

| Track | Scope | Owned files |
|---|---|---|
| T27 | Failing tests MX1 to MX8 and MX10 | new `hub/api/metrics_test.go`, new `hub/cli/stats_test.go`, new `hub/cli/testdata/metrics/` |
| T28 | Failing tests MX11, MX12 | new `node/Tests/ULINodeHubTests/TrainingTokensTests.swift` |
| T29 | Failing tests MX13, MX14 | `hub/api/metrics_test.go`, `hub/cli/stats_test.go` and its fixture, `node/Tests/ULINodeHubTests/TrainingTokensTests.swift` (additions only) |
| F44 | Node kind in heartbeats, events and stats | `hub/wire/wire.go`, `hub/api/metrics.go`, `hub/api/api.go`, `hub/api/nodes.go`, `hub/cli/stats.go`, `node/Sources/ULINode/Hub/HubWire.swift`, `node/Sources/ULINode/Hub/HostedNode.swift`, the standalone node's heartbeat |
| F43 | Tokens trained on the node and on the wire | `hub/wire/wire.go`, `hub/jobs/jobs.go`, `node/Sources/ULINode/Hub/HubWire.swift`, `node/Sources/ULINode/Hub/JobRunner.swift` |
| F41 | The event log and the capture in the job routes and the chat proxy | new `hub/api/metrics.go`, `hub/api/api.go`, `hub/api/jobs.go`, `hub/api/nodes.go` |
| F42 | `uli stats` | new `hub/cli/stats.go`, `hub/cli/cli.go` |
| K5 | Docs and the terms line | `docs/reference/hub-api.md`, `docs/developer/hub-and-cli.md`, `docs/tester/terms.md`, a changelog fragment; the site's data page in `uli-web` |

Order: T27 and T28, then F41, F42 and F43 in one context, then T29 and F44, then K5, then one review.

## 7. Amendment of 2026-11-03 (audit R12)

The audit of waves 23 and 24 found that `uli stats` loses a job's training hours when its start and end fall on different UTC days, and that chats refused before routing write no event. Wisdom Okechukwu chose D10 and D11 on 2026-11-03; D9 and D12 follow from section 1 and MX13.

| # | Decision |
|---|---|
| D9 | Every chat request that passes the key check writes one `chat` event, including a request the chat route refuses before routing (400, 404, 409, 413). A request refused before routing names no node. A 401 or 405 is answered before the chat route and writes none, since a 401 has no tester |
| D10 | `uli stats` finds each job's `job_started` in any day file. A line outside the range that cannot be read is skipped with a warning on stderr; a line inside the range that cannot be read fails the report, as before. A job's training hours, tokens trained, examples and node kind count on the UTC day of its `job_ended`, so a range or a `--daily` row holds the job when its `job_ended` falls inside it. A job's kind is its `job_started`'s `node_kind`, else its `job_ended`'s |
| D11 | A chat that names no node counts in the totals and in failed requests, and in no per-kind figure |
| D12 | The job record keeps the node kind from the first assignment, so `job_ended` carries `node_kind` after a hub restart, before the node's next heartbeat |

| Test | Pass when |
|---|---|
| MX15 | Chats refused with 400 (bad body, bad name, bad messages), 404, 409 and 413 each write one `chat` event with that status and no `node_kind` |
| MX16 | A job started on one UTC day and ended on the next counts its hours, tokens and kind on the end day, in `--daily` rows and in a `--from` range that starts on the end day |
| MX17 | A 503 no-node chat counts in `chats_base` and `chats_failed` and in no per-kind column, in JSON, table and CSV |
| MX18 | After a hub restart with no heartbeat since, a cancel and an adapter upload each write `job_ended` with the `node_kind` of the job's start |
| MX20 | A truncated line in a day file outside the range leaves `uli stats` exit 0 with the report and a warning on stderr naming the file; the same line inside the range exits 1 |
| MX19 | `job_ended` carries `examples` and `epochs`; a cancel through the API writes `job_ended` with outcome `cancelled`; a 503 chat writes its event; an event just before 00:00 UTC lands in that UTC day's file whatever the local zone; a stream whose final `usage` line has no trailing newline still records its tokens; `uli stats` takes the mean of the middle two for an even count of queue waits, and counts a 404 chat as failed |

## 8. Rollout, rollback, removal

Metrics start when the new hub starts; older days have none. Removing them is deleting `metrics/` and the recording calls; the API and the job records do not depend on them.
