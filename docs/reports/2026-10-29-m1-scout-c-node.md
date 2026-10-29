# M1 scout C: node, pins and harness, 2026-10-29

> Last updated: 2026-10-29

Read-only scout (`claude-haiku-5-5`), written to file by the orchestrator
because scouts cannot write. Nothing was built, run or edited, and
Layr-Labs/d-inference was not opened. Paths are under the repository root
unless they start with `vendor/`. Frozen record.

## 1. MLXLMServer

| Fact | Citation |
|---|---|
| HTTP framework is Hummingbird 2, declared `from: "2.23.0"` | `vendor/mlx-swift-lm/Libraries/MLXLMServer/HTTP/MLXServerApplication.swift:4`, `vendor/mlx-swift-lm/Package.swift:80` |
| OpenAI-style routes: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/models`, `/health`, `/metrics`, tokenize utilities | `MLXServerApplication.swift:44-229`, `Routing/MLXServerRoute.swift:17-40` |
| Streaming answers as server-sent events when `stream` is true | `MLXServerApplication.swift:98-101`, `:269-276` |
| Engine protocol `MLXServerEngine`: `availableModels`, `streamChatCompletion`, `tokenize`, `detokenize`, `applyTemplate` | `Runtime/MLXServerEngine.swift:129-137` |
| Events: `content`, `parsed`, `toolCall`, `toolCallDelta`, `info` | `Runtime/MLXServerEngine.swift:97-107` |
| A library user can supply its own engine: the protocol, `MLXOpenAIService.init(engine:...)`, `buildRouter` and `buildApplication` are public | `Runtime/MLXOpenAIService.swift:28`, `:49-53`; `MLXServerApplication.swift:41`, `:72-76` |
| `MLXLMServer` is a public library product | `vendor/mlx-swift-lm/Package.swift:34-36` |
| The shipped engine is not EngineV2: "Single-request server engine backed by MLXLMCommon.ModelContainer's serial actor ... batched concurrent serving lives downstream in the Darkbloom provider's ContinuousBatchingV2 bridge, not in this CLI engine" | `Runtime/MLXModelContainerEngine.swift:7-12`, `CLI/MLXServerRunner.swift:29-32` |
| The `EngineV2` type is never referenced in `MLXLMServer`; it is `public final class EngineV2` | `vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2/EngineV2.swift:119` |

## 2. uli's package and the cost of MLXLMServer

| Fact | Citation |
|---|---|
| Tools version 6.2; the spec says Swift 6.3 | `node/Package.swift:1`, `docs/specs/0001-uli-v1.md:99` |
| Products: library `ULINode`, executable `uli-bench`; no `uli-node` target | `node/Package.swift:12-13` |
| Vendor dependency by local path; `mlx-swift` pinned at `eedca444` | `node/Package.swift:16`, `:19-21` |
| No `unsafeFlags` in uli; the vendor's only one is in `MLXCXGrammar`, which `MLXLMServer` does not depend on | `vendor/mlx-swift-lm/Package.swift:436`, `:452`, `:152-164` |
| `MLXLMServer` adds `MLXVLM`, `MLXEmbedders`, the Hummingbird and HuggingFace products to uli's build | `vendor/mlx-swift-lm/Package.swift:152-164` |
| Hummingbird 2.28.0 is already resolved in uli's lock file, with all of its 15 package dependencies; no uli target imports it | `node/Package.resolved:23-27` |

Whether `MLXLMServer` compiles against uli was not checked; no build ran.

## 3. Pins

Run in `vendor/mlx-swift`, read-only:

| Command | Output |
|---|---|
| `git log --oneline eedca444..4926d3d9` | `4926d3d Pin mlx to 31f550af: fix the JIT head-dim split attention kernel` |
| `git log --oneline 4926d3d9..eedca444` | none |
| `git diff --stat eedca444 4926d3d9` | `Source/Cmlx/mlx` only, the submodule pointer `ff4bb35b` to `31f550af` |

d-inference's own pin was not checked; the spec states it
(`docs/specs/0001-uli-v1.md:103-106`).

## 4. Memory gate and system readings

| Fact | Citation |
|---|---|
| A training unit runs only when `m.active + headroom < m.limit`, MLX counters, headroom 1.5 GB | `node/Sources/ULINode/Scheduler.swift:240-244`, `:100`, `:116` |
| The gate is checked only between units; `shouldYield` reads no memory | `Scheduler.swift:225-252`, `:280-284` |
| Serving runs one request at a time, one decode token per unit | `Scheduler.swift:86`, `:320-358` |
| System readings exist for pressure level, free bytes, swap, CPU and GPU; the scheduler uses none of them | `node/Sources/ULIMeasure/System.swift:52-124` |

## 5. A2 harness

| Fact | Citation |
|---|---|
| Poisson arrivals, 0.2 requests per second default, four 10-minute arms in pairs | `node/Sources/uli-bench/A2.swift:50-56`, `Support.swift:23-25` |
| Requests go in process to `scheduler.submit`; uli has no HTTP code | `A2.swift:80`, `:91` |
| TTFT is first-token time minus enqueue time at the scheduler boundary | `A2.swift:95`, `Scheduler.swift:161`, `:344-346` |
| A2 calls `Scheduler` init, `start`, `submit`, `attach`, `detachJobAndWait`, `microStepReports`, `stop` | `A2.swift:45-143`, `Support.swift:198-203` |

## 6. Where the docs mention M1

Spec `docs/specs/0001-uli-v1.md` lines 35, 36, 103 to 106, 112, 185, 220,
231 to 233, 242, 253, 266, 268, 300 and 311; design 0001 line 75 (adapter
file format defined at M1); design 0003 line 45 (the idle hook becomes patch
`0003`); `patches/README.md` lines 16 and 18. In `docs/TASKS.md` line 40,
"M1" is a wave 4 track ID, not the milestone.

## Not found

1. A `uli-node` target, HTTP code, or any EngineV2, A4 or `LoRAContainer`
   use in `node/Sources`.
2. Patch `mlx-swift-lm/0003`.
3. The compiled dependency set with `MLXLMServer`.
