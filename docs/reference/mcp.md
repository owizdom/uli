# uli MCP server

> Last updated: 2026-11-02

`uli mcp` serves eight uli tools to an agent over the Model Context Protocol, on stdio. This page is for anyone adding that server to an agent: it lists each tool's inputs and outputs, the error text, the hub and key sources, and the client configuration.

## What it is

`uli mcp` is a subcommand of the `uli` binary. `runMCP` in `hub/cli/mcp.go` serves the tools on standard input and output, and the client starts the command as a child process. The command takes no arguments; any argument is a usage error. The server does not listen on a network port, and HTTP transport is not offered.

Standard output carries only MCP messages. `mcpEnv` in `hub/cli/mcp.go` points the tools' output at standard error, so no tool can write into the stream.

A tool that contacts the hub builds its own client through `tools.client` (`hub/cli/mcp.go`), which calls `newClient` and `readKey` (`hub/cli/cli.go`). `ULI_HUB` and `ULI_API_KEY` come from the server's environment (`hub/cmd/uli/main.go`), fixed when the server starts, so changing either one needs a restart. The key file `~/.uli/hub/api-key` is read on each call, so a key file created after the server starts is picked up.

## Hub address and key

Only tools that contact the hub read these two settings; `uli_check_dataset` contacts no hub. The server has no `--hub` flag.

| Setting | Source | Default |
|---|---|---|
| Hub URL | `ULI_HUB`, read by `newClient` in `hub/cli/cli.go` | `http://127.0.0.1:8080` |
| Hub key | `ULI_API_KEY` first, then the file `~/.uli/hub/api-key` on the machine running the server (`readKey`, `hub/cli/cli.go`) | None. A missing key is a tool error |

## Tools

The server registers eight tools in `NewMCPServer` (`hub/cli/mcp.go`). Each result is structured, and its field names are snake_case. The hint column gives the tool's MCP annotation.

### Inputs and hints

Each tool's input fields and MCP annotation hint, with required fields marked.

| Tool | Hint | Inputs |
|---|---|---|
| `uli_check_dataset` | `readOnlyHint` | `path` (string, required): absolute path of the dataset file |
| `uli_submit_job` | `destructiveHint` false | `path`, `base`, `name` (strings, required); `epochs` (int), `learning_rate` (float), `seed` (int), optional |
| `uli_job_status` | `readOnlyHint` | `ref` (string, required): job id or job name |
| `uli_list_jobs` | `readOnlyHint` | None |
| `uli_cancel_job` | `destructiveHint` true | `ref` (string, required): job id or job name |
| `uli_eval` | `destructiveHint` false | `model`, `path` (strings, required); `every` (int, optional, default 5); `record` (string, optional): job id or name; `system` (string, optional): text sent before each row |
| `uli_chat` | `destructiveHint` false | `model`, `message` (strings, required); `system` (string, optional, sent first) |
| `uli_list_nodes` | `readOnlyHint` | None |

`model` takes `BASE` or `BASE:ADAPTER`. The input types come from the Go structs `pathIn`, `submitIn`, `refIn`, `evalIn` and `chatIn` in `hub/cli/mcp.go`.

### Outputs

Each tool's output fields, as the JSON names the client receives.

| Tool | Output fields |
|---|---|
| `uli_check_dataset` | `rows`, `labels`, `bad_row_count`, `bad_rows` (first 10, each with `line` and `reason`; empty list when none), `bytes`, `sha256` |
| `uli_submit_job` | `job_id`, `name`, `state`, and `node` when a node took the job within 10 s |
| `uli_job_status` | `id`, `name`, `state`, `updates`, `total_updates`, `percent`, `epoch`, `elapsed_seconds`, `eta_seconds` (omitted when the hub has no estimate), `last_losses` (last 5, empty list when none), `eval` (`adapter` and `base`, each with `correct` and `total`, present when a result is stored), `adapter_model` (only when succeeded), `error` (only when failed) |
| `uli_list_jobs` | `jobs`: each with `name`, `id`, `state` and `percent`; newest first |
| `uli_cancel_job` | `id`, `name`, `state` |
| `uli_eval` | `correct`, `total`, `accuracy` (correct divided by total), `answers_path` |
| `uli_chat` | `answer`, `node` (from the `Uli-Node` header), `seconds` |
| `uli_list_nodes` | `nodes`: each with `node`, `base`, `live`, `queue_depth`, and `current_job` when the node runs one |

`state` is one of `queued`, `training`, `succeeded`, `failed` or `cancelled` (`jobs.State` in `hub/jobs/jobs.go`).

Behavior that the outputs do not show:

- `uli_check_dataset` parses the file locally with `jobs.ParseDataset`. It contacts no hub and needs no key.
- `uli_submit_job` runs the same local check as `uli submit` and refuses a file with bad rows before any request (`submitDataset`, `hub/cli/commands.go`). It waits up to `assignWait`, 10 s, for a node.
- `uli_eval` grades every n-th row with one request per row. It writes one JSON line per graded row to `answers_path`, in the format of `uli eval --answers`. It stores a result with `record` only when every request succeeded (`eval`, `hub/cli/mcp.go`).
- `uli_eval` with `system` sends that text as a system message before each row, as `uli eval --system-file` does. Without `system` no system message is sent (`eval`, `hub/cli/mcp.go`; `gradeRows`, `hub/cli/commands.go`). Grade a base model with the label list as `system`, and an adapter without it.
- `uli_chat` sends `enable_thinking` false in the chat request (`ask`, `hub/cli/commands.go`).

## Errors

A failed call returns an `isError` result with the text below. Arguments that fail a tool's input schema also come back as an `isError` result. For a `tools/call`, an unknown tool name or `params` that do not decode is a JSON-RPC protocol error, code -32602 (`github.com/modelcontextprotocol/go-sdk` v1.8.0: `callTool` in `mcp/server.go` for an unknown tool; `newMethodInfo` and `handleReceive` in `mcp/shared.go` for params that do not decode). `TestMC3` and `TestMC3Eval` in `hub/cli/mcp_test.go` check that hub errors come back as `isError`.

| Case | Text |
|---|---|
| The hub answered with an error | `hub error <code>: <message> (<METHOD> <path> returned <status>)`. `<code>` is `http_<status>` when the body has no code (`toolError`, `hub/cli/mcp.go`) |
| Eval, some requests failed, one a hub error | The hub text above, then `; N of M requests failed and count as wrong; the result was not recorded; answers are in <path>` |
| Eval, some requests failed, none a hub error | `N of M requests failed and count as wrong; the result was not recorded; answers are in <path>` |
| Submit refused for bad rows | `N bad rows in <path>, nothing uploaded`, then one line per bad row, first 10: `line L: reason` |
| No key | `no api key: set ULI_API_KEY or create ~/.uli/hub/api-key` (`newClient`, `hub/cli/cli.go`) |
| Arguments fail the tool's input schema, such as a missing required field or a wrong type | `validating "arguments": <schema error>`, set by `toolForErr` in `github.com/modelcontextprotocol/go-sdk` v1.8.0 (`mcp/server.go`) before any uli handler runs |
| Anything else | The local error text, for example a dataset file that cannot be read, or `every must be at least 1` |

Match on `hub error <code>: <message>` as text the result contains. In the eval case the count follows that text.

## Progress notifications

`uli_eval` sends one MCP progress notification after each graded row when the call carries a progress token (`eval`, `hub/cli/mcp.go`). The fields are:

- `progress`: rows graded so far.
- `total`: rows to grade.
- `message`: `graded D of T rows`.

Without a progress token, the tool sends no notifications.

## Client configuration

The examples run `uli` by name. The Makefile has no install target. The build below writes the binary into the `bin` directory of the `hub` module:

```sh
cd hub && go build -o bin/uli ./cmd/uli
```

Copy the binary onto the `PATH`, or replace `uli` in each example with its absolute path.

Keep the key in `~/.uli/hub/api-key` on the machine that runs the server, not in a config file. Add `ULI_HUB` or `ULI_API_KEY` to the environment only when the defaults do not apply.

### Claude Code

```sh
claude mcp add --transport stdio uli -- uli mcp
claude mcp add --transport stdio uli -e ULI_HUB=http://127.0.0.1:8080 -- uli mcp
```

The second form sets the hub address for the server. `-e` (`--env`) takes `KEY=value` pairs, as `claude mcp add --help` shows.

### Claude Desktop

Add this block to `~/Library/Application Support/Claude/claude_desktop_config.json`, then restart the app. Use an absolute path for `command` if the app does not find `uli` on the `PATH`.

```json
{
  "mcpServers": {
    "uli": {
      "command": "uli",
      "args": ["mcp"]
    }
  }
}
```

### Hermes Agent

Add this block to `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  uli:
    command: uli
    args: ["mcp"]
```

This repository does not run Hermes Agent. The block follows the command and arguments form that the client takes [INFERENCE]; see [design 0007](../design/0007-agent-interface-and-job-id-guard.md), section 3.

### Skill

Load the agent skill with the server. [skills/uli/SKILL.md](../../skills/uli/SKILL.md) gives the agent the flow, the dataset format, the poll interval and the errors to expect.

## Related

- [Run the hub and the uli CLI](../developer/hub-and-cli.md): the CLI commands the tools wrap.
- [Hub API](hub-api.md): the routes the tools call.
- [Design 0007](../design/0007-agent-interface-and-job-id-guard.md): the decision to add this server.
