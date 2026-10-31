# Provider host (HostedNode)

> Last updated: 2026-10-31

How a program that builds its own engine, such as the patched Darkbloom provider, hosts one uli node. The contract is [design 0006](../design/0006-m3-darkbloom-provider-patch.md) section 10. The code is `HostedNode` in `node/Sources/ULINode/Hub/HostedNode.swift` and the hosted mode of `EngineScheduler`.

## Environment

The provider-side host reads these variables only when `DARKBLOOM_ULI_RESEARCH` is `1`. `HostedNode.Options.fromEnvironment` applies them; an empty value counts as unset, and `HOME` in the given environment replaces the process home.

| Variable | Default | Meaning |
|---|---|---|
| `ULI_BASE_ID` | The slot's provider model id | Heartbeat `base`, and `<base>` in chat model names |
| `ULI_HUB_URL` | Unset | Hub base URL. Unset runs no `JobRunner` |
| `ULI_API_KEY` | `~/.uli/hub/api-key` | Hub key. Required when `ULI_HUB_URL` is set, else `ULIError.invalidConfig` |
| `ULI_NODE_ID` | `darkbloom-local` | Heartbeat `node` |
| `ULI_ADVERTISE_URL` | The URL the caller passes | Heartbeat `url` |
| `ULI_ADAPTERS_DIR` | `~/.uli/node/adapters` | The adapter store |
| `ULI_JOBS_DIR` | `~/.uli/node/jobs` | Job folders, wiped at start by `JobRunner.run` |

## Model routing

`HostedNode.route(model:baseID:)` returns `.base` for the base id alone, `.adapter(id)` for `<base>:<id>`, and `.notHosted` for any other name. An adapter id that fails `AdapterStore.validate` throws `ULIError.invalidAdapterID`.

## Refusals

`HostedNode.refusal(for:)` maps errors to the statuses and codes of `uli-node` (`NodeHTTPError.from`), so the hub passes them through unchanged.

| Error | Status | `code` |
|---|---|---|
| `invalidAdapterID` | 400 | `invalid_adapter_id` |
| `unknownAdapter` | 404 | `adapter_not_found` |
| `adapterNotServable` | 409 | `adapter_training` |
| `adapterRowMismatch` | 409 | `adapters_disabled` |
| `adapterCacheFull`, `engineRefused` | 429 | `engine_capacity` |
| `stopped` | 503 | `stopped` |
| Any other error | 500 | `internal_error` |

Image, video and audio content (400 `media_unsupported`) and `tools` (400 `tools_unsupported`) on an adapter request are refused by the provider hook, which sees the request body.

## Lifecycle

| Call | Behavior |
|---|---|
| `HostedNode(model:tokenizer:identity:options:)` | Accepts a `Qwen35Model` that is not a `Qwen35MoEModel`, or a `Qwen35TextModel`; else `invalidConfig`. Installs the adapter bank (`alreadyInstalled` on a second node over the same model), opens the store with `maxResident` = `maxAdaptersPerBatch + 1` |
| `loopObserver` | Passed to the host's `EngineV2` initializer |
| `engineStarted(_:)` | Attaches the engine, starts the scheduler, and with a hub starts a `JobRunner` task. A hub URL with no key throws `invalidConfig` |
| `admit`, `release` | Admission before the provider acquires its slot; see `EngineScheduler.admitHosted` |
| `bind`, `unbind` | Every engine request id, base requests with nil. `unbind` also records one finished request in the `RequestMeter` behind the heartbeat's `load.requestsPerMinute` |
| `stop()` | Cancels and awaits the runner, then stops the scheduler. Never shuts the engine down |

`HostedNode.identity(modelDirectory:)` resolves symlinks, takes `artifact` from the last path component, and takes `revision` and `weightHash` from `ModelProbe.probe`, as `uli-node` does.
