# Run the hub and the uli CLI

> Last updated: 2026-11-03

How to start the hub and drive a training job with `uli`. For developers with a built node; the command table and exit codes are here, the HTTP routes are in the [design](../design/0005-m2-hub-jobs-and-resume.md).

## Prerequisites

1. Go 1.27 or later. The hub module in `hub/` uses the standard library and the official MCP Go SDK, pinned in `hub/go.mod`.
2. A node that can reach the hub; see [Run the node](run-node.md).
3. A dataset of chat rows, one JSON object per line, each with an optional system message, one user message and one assistant message.

## Steps

1. Build the binary:

   ```sh
   cd hub && go build -o bin/uli ./cmd/uli
   ```

2. Start the hub. It listens on `127.0.0.1:8080` and keeps its files under `~/.uli/hub`:

   ```sh
   hub/bin/uli hub --addr 127.0.0.1:8080 --dir ~/.uli/hub
   ```

   The hub reads `ULI_API_KEY`. When it is unset the hub creates `~/.uli/hub/api-key` with mode 0600 on first start.

3. Submit a dataset. The CLI checks every row before it uploads and names each bad line:

   ```sh
   hub/bin/uli submit banking77.jsonl --base qwen3.5-9b --name banking77
   ```

   It prints the example, label and byte counts, the first and last four hex digits of the sha256, and the node that took the job. After 10 s without a node it says the job is queued for a node holding the base.

4. Watch the job. On a terminal the block redraws every 2 s. Otherwise each changed block prints as plain text. Ctrl-C leaves the job running:

   ```sh
   hub/bin/uli watch banking77
   ```

5. Chat with the finished adapter, or with the base through `/base`:

   ```sh
   hub/bin/uli chat qwen3.5-9b:banking77
   ```

6. Grade the adapter on held-out rows and record the result on the job:

   ```sh
   hub/bin/uli eval qwen3.5-9b:banking77 heldout.chat.jsonl --every 5 --record banking77
   ```

## Commands

Every command except `hub`, `mcp`, `tester` and `stats` takes `--hub URL`, default `ULI_HUB` or `http://127.0.0.1:8080`. The key comes from `ULI_API_KEY`, else `~/.uli/hub/api-key`. A missing key exits 2 before any request. `mcp` takes no flags, and a missing key there is a tool error instead; see the [MCP server](../reference/mcp.md) page. `tester` and `stats` work on the hub directory, take `--dir` instead and need no key.

| Command | Does |
|---|---|
| `uli hub [--addr A] [--dir D]` | Runs the hub |
| `uli submit FILE --base B --name N` | Validates, uploads and waits up to 10 s for assignment; optional `--epochs`, `--decay-epochs`, `--learning-rate`, `--seed`, `--checkpoint-every` |
| `uli watch REF` | Shows a job until it ends |
| `uli status` | Prints the jobs table and the nodes table |
| `uli chat MODEL` | Reads lines from stdin; `/base TEXT` asks the base model |
| `uli cancel REF` | Cancels a job |
| `uli eval MODEL FILE [--every 5] [--system-file F] [--answers FILE] [--record REF]` | Sends every n-th row greedily with `max_tokens` 32 and prints exact-match accuracy |
| `uli mcp` | Serves eight agent tools over stdio for an MCP client; see the [MCP server](../reference/mcp.md) page |
| `uli tester add NAME [--dir D]` | Adds a tester key and prints it once. `NAME` follows the job name rule; the default `--dir` is `~/.uli/hub` |
| `uli tester list [--dir D]` | Prints each tester's name and creation time, with `revoked` where it applies. It never prints a key |
| `uli tester revoke NAME [--dir D]` | Marks the tester revoked; the key fails on the hub's next request |
| `uli stats [--dir D] [--from DAY] [--to DAY] [--format table\|json\|csv] [--daily]` | Reports usage from the hub's metrics files, per tester and in total: jobs by outcome, examples and tokens trained, training hours, queue wait, adapter and base accuracy, chats, prompt and completion tokens and time to first byte, split by node kind with `darkbloom-provider` first. Days are UTC; the default range is every day with a file. A job's hours, tokens and kind count on the day it ended, wherever it started; a chat that names no node (refused before routing) counts in the totals and failed requests and in no per-kind figure. Outside the range, an unreadable line is skipped with a warning; inside it, the report fails |

The tester key rules and the routes a tester may call are in the [Hub API](../reference/hub-api.md) page, under Keys.

## Release, install and health scripts

| Script | Does | Result |
|---|---|---|
| `scripts/release/build.sh OUT_DIR` | Builds `uli` for darwin/arm64 | Writes `OUT_DIR/uli-darwin-arm64` and `OUT_DIR/uli-darwin-arm64.sha256` |
| `scripts/release/install.sh URL SHA256 [DEST_DIR]` | Downloads a build and checks its SHA-256 | Installs `uli` to `DEST_DIR`, default `$HOME/.local/bin`, with mode 755. On a mismatch it exits 1, installs nothing and leaves no temporary file |
| `scripts/alpha/health.sh` | Asks `$ULI_HUB/v1/nodes` with `ULI_API_KEY` | Exits 0 with a live node. Exits 1 otherwise, with the reason on standard error, and posts it to `ULI_ALERT_WEBHOOK` when that is set |

Each script states its usage and environment in its header comment.

`eval` grades with `Grade` in `hub/cli/commands.go`: it keeps the first line of the answer, trims it and compares it to the label exactly. A failed request counts as wrong and the run continues; the command then exits non-zero without recording. `--answers FILE` writes one JSON line per graded row with `index`, `query`, `expected`, `answer`, `correct` and, for a failed request, `error`.

## Verify

1. `uli status` lists the job and the node.
2. `uli watch` exits 0 when the job succeeded and 1 when it failed or was cancelled.
3. Exit codes are 0 for success, 1 for a failed request or a job that did not succeed, and 2 for usage errors.
4. `scripts/test-hub.sh` runs the CLI tests, which render against the golden files in `hub/cli/testdata`.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `no api key` and exit 2 | Neither `ULI_API_KEY` nor `~/.uli/hub/api-key` exists on the machine running the CLI |
| `line N: ...` and exit 1 on submit | Row N breaks the dataset rule; nothing was uploaded |
| Job stays queued | No live node reports the job's base; start a node with the same `--base-id` |

## Related

- [Design 0005](../design/0005-m2-hub-jobs-and-resume.md), section 6, for the CLI and sections 2 and 3 for the hub.
- [Run the node](run-node.md).
- [MCP server](../reference/mcp.md): the `uli mcp` tools, their inputs and outputs, and client configuration.
- [Tester quickstart](../tester/quickstart.md): the install and first run for an alpha tester.
