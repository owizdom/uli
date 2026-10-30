# Node HTTP API

> Last updated: 2026-10-29

The routes, request fields, model names and status codes of `uli-node`, for anyone writing a client. It is an OpenAI-style server over the EngineV2 driver, with no auth and no jobs API. With `--hub` it also registers with the hub and fetches adapters it lacks. To start it, see [Run the node](../developer/run-node.md).

## Model names

The `model` field names the base, or the base plus one stored adapter (`NodeEngine.resolve` in `node/Sources/uli-node/NodeEngine.swift`).

| Form | Meaning |
|---|---|
| `<base-id>` | The base model alone |
| `<base-id>:<adapter-id>` | The base with one stored adapter applied to this request |

The base id is `--base-id`, else the last component of the `--model` directory (`NodeOptions.resolvedBaseID`). An adapter id matches `^[a-z0-9][a-z0-9._-]{0,63}$` (`AdapterStore.validate`). The split is at the first colon.

## Routes

Routes come from `MLXServerApplication.buildRouter` in the vendored `MLXLMServer`; the engine answers them as follows.

| Route | Behavior |
|---|---|
| `POST /v1/chat/completions` | Chat completion, JSON or SSE when `stream` is true. Also at `/chat/completions` |
| `GET /v1/models` | The base and `<base-id>:<adapter-id>` for every stored adapter. Also at `/models` |
| `GET /health` | `{"status":"ok", ...}`. Also at `/v1/health` |
| `POST /tokenize`, `POST /detokenize` | The base tokenizer |
| `POST /apply-template` | Token ids of the chat template, as chat completions render them. `tools` is refused with 400 |
| `GET /props`, `GET /metrics` | Server properties and Prometheus text from the library |

Other library routes (`/v1/completions`, `/v1/responses`, `/v1/embeddings`) are mounted. Completions and responses go through the same engine and refusals. Embeddings answer 501 because no embedding engine is configured.

## Chat completion request fields

| Field | Behavior |
|---|---|
| `model` | Required; see model names |
| `messages` | Role and text content. Rendered with the base tokenizer's chat template, `enable_thinking` false |
| `max_tokens` | Default 256 |
| `temperature` | Default 0 (greedy) |
| `top_p` | Default 1 |
| `seed` | Accepted with `temperature` 0 or unset. With `temperature` above 0 the request is refused with 400, because the engine takes no seed |
| `stream` | True answers `text/event-stream` chunks ending with `data: [DONE]` |
| `stream_options.include_usage` | Handled by the library |
| `tools` | Refused with 400 |
| `stop` | A non-empty list is refused with 400 |
| image, video or audio content parts | Refused with 400 |

Generation stops at `<|im_end|>` or `<|endoftext|>` when the tokenizer has them, or at `max_tokens`. Fields not listed (for example `logprobs`, `top_k`, penalties) are not read by the engine and have no effect. `logprobs` is not supported: the server library's request type has no such field, so the node cannot refuse it (design 0004 amendment 5).

## Status codes

Refusals use the OpenAI error body with a `code` (`NodeHTTPError` in `node/Sources/uli-node/NodeEngine.swift`). Streaming requests are refused before the first byte, because the engine waits for the first event.

| Status | Cause | `code` |
|---|---|---|
| 400 | Invalid adapter id | `invalid_adapter_id` |
| 400 | `tools`, `stop`, media, or `seed` with sampling | `tools_unsupported`, `stop_unsupported`, `media_unsupported`, `seed_unsupported` |
| 404 | Base id differs from the served one | `model_not_found` |
| 404 | Adapter id valid but not stored, and no hub is set or the hub does not hold it | `adapter_not_found` |
| 409 | The named adapter is attached to a trainer | `adapter_training` |
| 409 | Adapter requests are disabled after an engine fault | `adapters_disabled` |
| 429 | Engine at capacity, or every adapter in memory is pinned (a request over the four-adapter cap waits instead) | `engine_capacity` |
| 502 | The hub could not be reached for an adapter, sent bytes with the wrong sha256, or sent a file the store refuses | `adapter_fetch_failed` |
| 503 | The node is shutting down | `stopped` |

## Adapter fetch

With `--hub`, a request for `<base-id>:<adapter-id>` whose adapter the store lacks first fetches it with `GET /v1/adapters/{id}` on the hub (`NodeEngine.fetch`). The steps:

1. A 404 from the hub answers the usual 404 `adapter_not_found`.
2. The bytes must hash to the answer's `Uli-Sha256`, else the request answers 502 `adapter_fetch_failed` and nothing is stored.
3. `AdapterStore.importFile` stores the file with origin `hub`, using `Uli-Rank` and `Uli-Scale`, through `EngineScheduler.runOnIdle`. A refused file answers 502 `adapter_fetch_failed`.
4. The request then proceeds. Fetches run one at a time, so concurrent requests for one adapter cause one download.

## Hub registration

With `--hub`, `JobRunner` (`node/Sources/ULINode/Hub/JobRunner.swift`) posts a heartbeat to the hub every 2 s and runs the training job the hub assigns. The node opens no new route for this. The hub routes, headers and reply shape are in [Hub HTTP API](hub-api.md); the job lifecycle on the node is in [Design 0005, section 3.4](../design/0005-m2-hub-jobs-and-resume.md).

| Heartbeat field | Source |
|---|---|
| `node`, `instance`, `url`, `base`, `baseIdentity` | `NodeIdentity`; `instance` is a new UUID per process |
| `adapters` | `AdapterStore.storedIDs`, `residentIDs` and the resident cap |
| `queueDepth` | `EngineScheduler.queueDepth` |
| `load` | `RequestMeter` for chat requests per minute; `EngineScheduler.microStepReports` of the last 60 s for `trainingShare` and `longestPieceSeconds` |
| `job` | The job's phase, counters, per-update losses starting at `losses.from`, outcome and `dataDeleted` |

After a restart the first report of a restored job has `losses.from` equal to the checkpoint's update count plus 1, so the hub keeps the history up to the checkpoint and replaces the rest.

## Not served

- Authentication: bind to loopback, the default of `--host`.
- A jobs API on the node. Jobs arrive in heartbeat replies from the hub.

## Related

- [Run the node](../developer/run-node.md)
- [Adapter file format](adapter-format.md)
- [Hub HTTP API](hub-api.md)
- [Design 0004, section 6](../design/0004-m1-adapter-serving-on-enginev2.md)
