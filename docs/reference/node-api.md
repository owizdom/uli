# Node HTTP API

> Last updated: 2026-10-29

The routes, request fields, model names and status codes of `uli-node`, for anyone writing a client. It is an OpenAI-style server over the EngineV2 driver, with no auth and no jobs API. To start it, see [Run the node](../developer/run-node.md).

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
| 404 | Adapter id valid but not stored | `adapter_not_found` |
| 409 | The named adapter is attached to a trainer | `adapter_training` |
| 409 | Adapter requests are disabled after an engine fault | `adapters_disabled` |
| 429 | Engine at capacity, or every adapter in memory is pinned (a request over the four-adapter cap waits instead) | `engine_capacity` |
| 503 | The node is shutting down | `stopped` |

## Not served

- Authentication: bind to loopback, the default of `--host`.
- A jobs API for training. Training runs in process through `uli-bench` and the tests.
- Hub registration.

## Related

- [Run the node](../developer/run-node.md)
- [Adapter file format](adapter-format.md)
- [Design 0004, section 6](../design/0004-m1-adapter-serving-on-enginev2.md)
