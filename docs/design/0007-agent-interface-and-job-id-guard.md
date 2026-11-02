# Design 0007: an agent interface, and the job id guard

> Last updated: 2026-11-02

Status: Approved by Wisdom Okechukwu on 2026-11-02, with section 9's questions answered as recommended: the official SDK, L1 at 200 rows for 1 epoch, and `uli_cancel_job` included.

Phase 0's first wave in the [roadmap](../roadmap.md): an agent such as Hermes Agent or Claude Code trains a uli adapter and chats with it with no human step, through an MCP server and a skill file. The same wave closes two M2 follow-ups that an agent caller makes urgent: a crafted job id must not reach outside the node's jobs folder, and `uli watch` must show real progress mid-run.

Evidence read for it: scouts S11 (hub API, names and ids, progress, keys) and S12 (MCP Go SDK, client configuration, Agent Skills), both 2026-11-02, `claude-haiku-5-5`. Citations name a file and line at `425bec5`.

## 1. Objective

An agent with shell access on a Mac that can reach a uli hub can, using only the tools below and the skill file:

1. Check a dataset file and see its row, label and bad-row counts.
2. Submit it as a job.
3. Follow the job to its end.
4. Grade the adapter against the base on held-out rows.
5. Chat with `<base>:<adapter>`.

No job id the hub sends can make a node create or delete anything outside its jobs folder.

## 2. Non-goals

- Remote MCP over HTTP. The server speaks stdio only and runs beside the agent.
- Per-customer keys, accounts or TLS. Those are Phase 1. The MCP server uses the one hub key, as the CLI does.
- Datasets passed inline in a tool call. The agent writes a file and passes its path.
- A tool that blocks until a job ends. Jobs take hours; the agent polls.
- Changes to the hub API, the node protocol or the trainer.
- Testing against every agent. The live test uses Claude Code; Hermes Agent and Claude Desktop get documented configuration only.

## 3. Facts the design rests on

| Fact | Source |
|---|---|
| The CLI's client, key lookup and request helper are reusable in package `cli` | `hub/cli/cli.go:128` `newClient`, `:144` `readKey`, `:167` `do`, `:197` `getJSON` |
| Submit parses the dataset locally, prints counts, refuses bad rows, then POSTs the raw file | `hub/cli/commands.go:105-171` |
| Eval grades client-side: every n-th row, first line exact match, a failed request aborts the run | `hub/cli/commands.go:375-378`, `:391-464` |
| Chat sends one user message with `enable_thinking` false and reports the serving node | `hub/cli/commands.go:304-324`, `:327-371` |
| Hub errors arrive as `{"error":{message,type,code}}` with stable codes such as `name_taken`, `job_not_found`, `no_node_for_model` | `hub/api/api.go:219-225` and S11 |
| Job names are checked against `^[a-z0-9][a-z0-9._-]{0,63}$` at create | `hub/jobs/jobs.go:140-151` |
| Job ids are made only by `newID` as `j-` plus 8 hex digits, and `Store.Open` takes the id from `job.json` without checking it | `hub/api/jobs.go:99-110`, `hub/store/store.go:46-70` |
| The node builds the job directory from the id before its guard, and the guard's failure path deletes that directory | `node/Sources/ULINode/Hub/JobRunner.swift:196`, `:199-201`, `:253-254`, `:400` |
| `epoch`, `percent`, `elapsedSeconds` and `etaSeconds` are computed in the hub's view and never stored, so `job.json` holds zeros while GET returns real values. A GET at 90.8% on 2026-10-31 returned `epoch` 3 and `percent` 90.8 | `hub/api/api.go:167-186`; live read during the M3 run |
| The official MCP Go SDK v1.8.0 (2026-09-14) needs Go 1.25; the hub is on Go 1.27 and has no third-party dependency today | S12; `hub/go.mod` |
| Claude Code, Claude Desktop and Hermes Agent all start a local stdio server from a command and arguments | S12 |

## 4. Decisions

| # | Question | Decision |
|---|---|---|
| D1 | Where the server lives | A `uli mcp` subcommand of the existing binary, in package `cli` (`hub/cli/mcp.go`), so it shares the client, key lookup, dataset parser, grader and chat request with the CLI. Nothing is duplicated |
| D2 | MCP library | The official Go SDK at v1.8.0, pinned in `hub/go.mod`, imported only by `hub/cli/mcp.go`. It is the hub's first dependency; see section 9, Q1 |
| D3 | Transport | stdio only. Standard output carries only MCP messages; every log line goes to standard error |
| D4 | Errors | A hub error becomes a tool result with `isError` true, carrying the hub's `code` and `message`. Protocol errors are reserved for malformed calls. A missing key returns a tool error naming `ULI_API_KEY` and `~/.uli/hub/api-key` |
| D5 | Refactor | `runSubmit`, `runStatus`, `runCancel`, `runEval` and the chat path each split into a function that returns a result struct and a thin printer. CLI output does not change; the existing CLI tests are the guard |
| D6 | Job id rule | One rule on both sides: `^j-[0-9a-f]{8}$`. The hub refuses to load a `job.json` whose id breaks it. The node checks the id before it builds any path, and `end()` removes only a direct child of the jobs folder |
| D7 | Skill file | `skills/uli/SKILL.md` in the Agent Skills format, name `uli`. It teaches the flow, the dataset format, the poll interval, what eval measures and what the tools refuse |

### 4.1 Tools

Each tool has typed input and output. Read-only tools carry `readOnlyHint`; `uli_cancel_job` carries `destructiveHint`.

| Tool | Input | Output | Wraps |
|---|---|---|---|
| `uli_check_dataset` | `path` | rows, labels, bad rows (first 10 with line and reason), bytes, sha256 | the local parse in `runSubmit` |
| `uli_submit_job` | `path`, `base`, `name`, optional `epochs`, `learning_rate`, `seed` | job id, name, state, assigned node if any within 10 s | `runSubmit` |
| `uli_job_status` | `ref` (id or name) | state, updates of total, percent, epoch, elapsed and eta seconds, last 5 losses, eval results, adapter model name when succeeded, error when failed | `GET /v1/jobs/{ref}` |
| `uli_list_jobs` | none | name, id, state and percent per job, newest first | `GET /v1/jobs` |
| `uli_cancel_job` | `ref` | final state | `runCancel` |
| `uli_eval` | `model`, `path`, optional `every` (default 5), `record` | correct, total, accuracy, path of the per-row answers file | `runEval` |
| `uli_chat` | `model`, `message`, optional `system` | answer, node, seconds | `ask` |
| `uli_list_nodes` | none | node id, base, live, queue depth, current job | `GET /v1/nodes` |

`uli_eval` runs one request per graded row (100 rows at the default), which takes about a minute through a live node. It sends MCP progress notifications per row when the client passes a progress token.

## 5. Acceptance tests

Unit and integration tests run offline against an `httptest` hub and an in-memory MCP transport.

| Test | Pass when |
|---|---|
| MC1 | `tools/list` returns exactly the 8 tools of section 4.1, each with an input schema, and the hints stated there |
| MC2 | Through an in-memory MCP client against a fake hub: check, submit, status (queued, training, succeeded), eval with `record`, chat and cancel each return the output of section 4.1, and the fake hub sees the same requests the CLI sends |
| MC3 | Each hub error code the tools can meet (`invalid_dataset`, `invalid_name`, `name_taken`, `job_not_found`, `job_finished`, `no_node_for_model`, `node_unreachable`, `unauthorized`) comes back as `isError` with that code; none is a protocol error |
| MC4 | A dataset with bad rows: `uli_check_dataset` lists them and `uli_submit_job` refuses without contacting the hub |
| MC5 | Running `uli mcp` as a subprocess and completing `initialize` and `tools/list`, standard output holds only valid JSON-RPC lines |
| MC6 | No key: every tool that contacts the hub returns `isError` naming both key sources |
| MC7 | The CLI's existing tests pass unchanged after the D5 refactor |
| MC8 | `skills/uli/SKILL.md` has valid frontmatter (name `uli`, description at most 1024 characters) and names every tool in section 4.1 |
| JG1 | Node: an assignment with id `..`, `.`, empty, `a/b`, `../x`, `J-0000000A`, or 200 characters fails the job, and a sentinel file in the jobs folder's parent and one beside the jobs folder still exist |
| JG2 | Node: `end()` removes nothing that is not a direct child of the jobs folder, whatever the job's id |
| JG3 | Hub: `Store.Open` refuses a `job.json` whose id breaks the rule and loads the rest |
| WP1 | Hub: a job in `training` with updates reported returns non-zero `epoch`, `percent` and `elapsedSeconds` from `GET /v1/jobs/{ref}`, and `uli watch` renders them |
| L1 | Live, on the 16 GiB M1 Pro: Claude Code, given only the skill and the server added with `claude mcp add`, checks a 200-row Banking77 sample, submits it for 1 epoch, polls to `succeeded`, runs `uli_eval` on 100 held-out rows and chats once with the adapter. No human action between the prompt and the final answer. The transcript and the job record go to `docs/reports/evidence/` |

L1 meets the roadmap's exit sentence for this item. It proves the loop, not accuracy: 1 epoch on 200 rows is about 50 updates, roughly 15 minutes at A1's rate.

## 6. Pre-mortem

It is a week later and the person who asked could not use it. Why:

1. Their agent connects but the tools fail with `unauthorized`, because the hub key lives on another machine. Mitigation: MC6's message, and the skill's first section on where the key comes from.
2. Something writes to standard output and breaks the stdio stream. Mitigation: MC5, and D3's rule enforced by routing the CLI printers through a writer the MCP path never sets to stdout.
3. The agent polls every second for hours, or gives up after a minute. Mitigation: the skill states a 60 s poll interval and the expected duration from the job's eta.
4. The agent reads 87% from `uli_eval` and reports the adapter as better without the base number. Mitigation: the skill tells it to eval the base on the same rows and report both, as A8 does.
5. The SDK changes its API. Mitigation: the pin, and MC1 to MC5 run on every hub test run.
6. Hermes Agent's configuration differs from the documented one. Mitigation: the requester is the first tester; the reference page gives the command and arguments, which every client takes.
7. The id guard rejects a real hub id. Mitigation: one regex shared in spirit with `newID`, and JG1 includes a valid id that must pass.

## 7. Tracks

| Track | Scope | Owned files |
|---|---|---|
| T23 | Failing tests MC1 to MC8 | new `hub/cli/mcp_test.go`, `hub/cli/testdata/mcp/` |
| T24 | Failing tests JG1 to JG3, WP1 | `node/Tests/ULINodeHubTests/JobIDGuardTests.swift` (new), `hub/store/store_test.go`, `hub/api/progress_test.go` (new) |
| F35 | The MCP server, the D5 refactor, the skill | `hub/cli/mcp.go` (new), `hub/cli/commands.go`, `hub/go.mod`, `hub/go.sum`, `skills/uli/SKILL.md` (new) |
| F36 | The id guard on both sides | `node/Sources/ULINode/Hub/JobRunner.swift`, `hub/store/store.go` |
| K3 | Docs | `docs/reference/mcp.md` (new), `docs/developer/hub-and-cli.md`, `docs/reference/hub-api.md` |

T23 and T24 run in parallel, then F35 and F36 in parallel, then review, then L1.

## 8. Rollout, rollback, removal

`uli mcp` is a new subcommand; nothing calls it unless an agent is configured to. Removing it is deleting `hub/cli/mcp.go`, the skill and the dependency. The id guard only refuses ids the hub never produces, so rolling it back changes no successful job.

## 9. Questions for the approver

| # | Question | Recommendation |
|---|---|---|
| Q1 | Take the official MCP Go SDK as the hub's first dependency, or write the stdio JSON-RPC by hand (initialize, tools/list, tools/call, progress) with no dependency? | The SDK. Hand-written protocol code is where spec drift and stdout bugs hide, and the SDK is maintained by the MCP project. The pin and one importing file keep it contained |
| Q2 | L1's job: 200 rows for 1 epoch (about 15 minutes), or the full Banking77 job (about 7 hours) on the 16 GiB Mac? | 200 rows, 1 epoch. The exit is about the agent completing the loop; accuracy is already measured |
| Q3 | Include `uli_cancel_job`? An agent can then stop a job it did not start, since there is one key | Include it. With one key a human can do the same today; Phase 1's per-customer keys scope it |
