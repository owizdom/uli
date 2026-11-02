# Design 0008: private alpha readiness

> Last updated: 2026-11-02

Status: Proposed 2026-11-02, awaiting Wisdom Okechukwu.

The roadmap's Now items 1 to 8 that need no money: what lets an outside tester install `uli`, train on their own data and chat with the result, on a hub that serves several testers without one seeing another's work. Item 6, the sign-up form, is done.

## 1. Objective

A tester with a key from the operator can, with no help:

1. Install `uli` with one command and check it is the published build.
2. Follow a quickstart to submit a job, watch it, grade it against the base given the label list, and chat with the adapter, through the CLI or an agent.
3. Read one page that says what is stored, who can read it and when it is deleted.

On the hub, each tester sees, cancels, grades and chats with only their own jobs and adapters. The operator keeps the one hub key for nodes and for everything else, and can add and revoke tester keys without a restart. A health check says whether the hub and a live node answer, and alerts when they do not.

## 2. Non-goals

- Accounts, sign-in, billing or quotas. Keys are issued by hand.
- Per-tester job names. Names stay unique across the hub; `name_taken` may tell a tester that a name is used.
- Hiding which bases the nodes hold.
- The rented host itself, HTTPS and the domain (Now items 9 and 10, which need money).
- A signed or notarized binary. The install script downloads with `curl`, which sets no quarantine flag [INFERENCE: confirmed on a tester's Mac before the alpha].

## 3. Decisions

| # | Decision |
|---|---|
| D1 | Two kinds of key. The hub key (today's key) is the operator key: every route, as now. A tester key is listed in `testers.json` in the hub directory as a name, the SHA-256 of the key, a creation time and a revoked flag. The key itself is printed once and never stored |
| D2 | The hub reads `testers.json` again when its modification time changes, so add and revoke take effect on the next request |
| D3 | A job records `owner`: the tester's name, or empty for the operator. Records written before this change load with an empty owner |
| D4 | With a tester key: `POST /v1/jobs` sets the owner; `GET /v1/jobs` lists only the tester's jobs; any job route for another owner's job answers 404 `job_not_found`; chat with `<base>:<adapter>` where the adapter's job has another owner answers 404 `adapter_not_found`; chat with a bare base is allowed; node routes (heartbeat, dataset, checkpoint, adapter upload and download) answer 404; `GET /v1/nodes` omits `current_job` |
| D5 | `uli tester add NAME`, `uli tester list` and `uli tester revoke NAME`, each with `--dir` for the hub directory. Names follow the job name rule. `list` never prints a key |
| D6 | `uli_eval` takes an optional `system` text, sent before each row as `uli eval --system-file` does. The skill tells the agent to eval the base with the label list as the system text, and the adapter without it |
| D7 | `scripts/release/build.sh` builds `uli` for macOS arm64 with its SHA-256. `scripts/release/install.sh` downloads a given build, checks the SHA-256, refuses on a mismatch, and installs to `~/.local/bin` |
| D8 | `scripts/alpha/health.sh` asks the hub for `/v1/nodes` with the operator key. Exit 0 when the hub answers and at least one node is live; 1 otherwise, with the reason on one line, posted to `ULI_ALERT_WEBHOOK` when set |
| D9 | Docs for testers live in a new `docs/tester/` folder: a quickstart and the data terms |

## 4. Acceptance tests

All run offline: Go tests against `httptest`, shell scripts against a local server.

| Test | Pass when |
|---|---|
| TK1 | A job created with a tester key has that owner, also after the hub restarts |
| TK2 | Testers A and B each see only their own jobs in `GET /v1/jobs`; the operator sees both |
| TK3 | With B's key, get, cancel, eval record and dataset on A's job answer 404 `job_not_found` |
| TK4 | With B's key, chat with A's adapter answers 404 `adapter_not_found`; with A's key it is proxied; a bare base is proxied for both |
| TK5 | A tester key on every node route answers 404 |
| TK6 | A revoked key answers 401 on the next request, with no restart; an added key works on the next request |
| TK7 | `uli tester add` prints the key once; `testers.json` holds only its SHA-256 and has mode 0600; `list` shows names and state, no key; a bad name is refused |
| TK8 | `GET /v1/nodes` with a tester key has no `current_job` |
| TK9 | Every existing hub test, including MC1 to MC8, passes unchanged with the operator key |
| EV1 | `uli_eval` with `system` sends it before each row, and without it sends what it sends today |
| SK1 | The skill names the `system` input and says to give the base the label list |
| IN1 | `install.sh` installs a build whose SHA-256 matches, and refuses one that does not, leaving nothing installed |
| HC1 | `health.sh` exits 0 with a live node, 1 with the hub down, 1 with no live node, and posts to the webhook only on failure |

## 5. Pre-mortem

It is three weeks later and a tester could not use uli. Why:

1. They saw another tester's job. Mitigation: TK2 to TK5, one test per route.
2. The install script ran but macOS blocked the binary. Mitigation: confirm on a second Mac before the alpha; fall back to the $99 signing.
3. The operator lost a tester's key. Mitigation: keys are printed once by design; `revoke` and `add` issue a new one.
4. The hub silently went down overnight. Mitigation: HC1, run every five minutes on the host.
5. The tester's agent graded the base without labels and reported a meaningless gap. Mitigation: EV1, SK1.

## 6. Tracks

| Track | Scope | Owned files |
|---|---|---|
| T25 | Failing tests TK1 to TK9, EV1, SK1 | new `hub/api/testers_test.go`, new `hub/cli/tester_test.go`, `hub/cli/mcp_test.go` (EV1, SK1 only) |
| T26b | Failing tests IN1, HC1 | new `scripts/release/test_release.sh`, new `scripts/alpha/test_health.sh` |
| F38 | Tester keys and owners in the hub | `hub/api/api.go`, `hub/api/jobs.go`, `hub/api/nodes.go`, `hub/jobs/jobs.go`, new `hub/api/testers.go` |
| F39 | `uli tester`, `uli_eval` system, the skill | `hub/cli/cli.go`, `hub/cli/commands.go`, `hub/cli/mcp.go`, new `hub/cli/tester.go`, `skills/uli/SKILL.md` |
| F40 | Release, install and health scripts | new `scripts/release/build.sh`, new `scripts/release/install.sh`, new `scripts/alpha/health.sh` |
| K4 | Tester docs and reference updates | new `docs/tester/quickstart.md`, new `docs/tester/terms.md`, `docs/reference/hub-api.md`, `docs/reference/mcp.md`, `docs/developer/hub-and-cli.md`, a changelog fragment |

Order: T25 and T26b, then F38 with F40, then F39 (it builds on F38's owner field), then K4, then one review. Item 7's link on the site is a one-line change in the separate `uli-web` repository, which the approver pushes.

## 7. Rollout, rollback, removal

With no `testers.json`, the hub behaves exactly as today. Removing tester keys is deleting the file. The owner field is ignored by older readers.
