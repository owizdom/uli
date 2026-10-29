# M1 scout A: driving EngineV2, 2026-10-29

> Last updated: 2026-10-29

Read-only scout (`claude-haiku-5-5`), written to file by the orchestrator
because scouts cannot write. Nothing was built, run or edited, and
Layr-Labs/d-inference was not opened. `CBV2` is
`vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`. Qwen3.5
line numbers are the pin's (`git show HEAD:`); uli's patches shift later
lines in the working tree. [I] marks an inference from code, not a run.
Frozen record.

## 1. Public API

| Operation | Signature or fact | Citation |
|---|---|---|
| Construct | `EngineV2(model: CBv2SteppableModel, layerKinds:, backend:, cacheProvider:, sampler:, detokenizerFactory:, schedulerConfig:, loopConfig:, admissionConfig:, prefixCache:, ..., mtpDrafter: nil, mtpConfig:, ...)`; no tokenizer parameter, the tokenizer enters through `CBv2TextDetokenizerFactory(tokenizer:)` | `CBV2/EngineV2.swift:274-295`; `CBV2/DetokenizerBridgeV2.swift:61-66` |
| Wrap a model | `CBv2SteppableLanguageModelAdapter(_ model: any LanguageModel)` | `CBV2/SteppableAdapterV2.swift:19-27` |
| Submit | `submit(_ request: CBv2Request) throws -> AsyncStream<CBv2Event>`; throws on capacity, full queue, shutdown, duplicate id | `CBV2/EngineV2.swift:1395-1402` |
| Stream | `CBv2Event.delta(text:tokens:logprobs:)` and `.finished(reason:usage:)` | `CBV2/CBv2Contracts.swift:970-971` |
| Cancel | `cancel(_ id:)`, applied at the next step boundary | `CBV2/EngineV2.swift:1806-1808`; `CBV2/EngineLoopV2.swift:2948`, `:6135` |
| Shut down | `shutdown() async`: rejects new work, drains, 10 s timeout | `CBV2/EngineV2.swift:1892-1902`; `CBV2/EngineLoopV2.swift:1270-1305`, `:355` |

## 2. An MIT driver in the package

`MLXLMServer` does not use EngineV2; its engine is the single-request
`ModelContainer` actor (`Libraries/MLXLMServer/CLI/MLXServerRunner.swift:29-41`,
`Runtime/MLXModelContainerEngine.swift:7-12`). The package's one EngineV2
driver is the benchmark library `BenchCBv2Core`: `makeV2Engine` builds the KV
backend and caches and constructs EngineV2 with the steppable adapter and a
text detokenizer (`vendor/mlx-swift-lm/Sources/BenchCBv2Core/BenchCBv2RealModel.swift:278-352`).
Tests construct EngineV2 with Qwen3.5
(`vendor/mlx-swift-lm/Tests/MLXLMTests/Qwen35PagedExecutionTests.swift:82-97`).
Path from construction to the loop: `EngineV2.init` to `EngineLoopV2.start()`
to `engineStep()` (`CBV2/EngineV2.swift:1081`, `:1114`;
`CBV2/EngineLoopV2.swift:1250-1257`, `:2902`).

## 3. Loop, thread and idle

| Fact | Citation |
|---|---|
| The loop runs on a private serial `DispatchQueue`, `com.eigen.cbv2.engine` | `CBV2/EngineLoopV2.swift:892-893` |
| Idle branch: `guard scheduler.hasWork else { ... scheduleIdleRecheck(); return }` | `CBV2/EngineLoopV2.swift:3115-3132` |
| Idle re-arms with `asyncAfter`, every `idleRecheckInterval`, default 0.001 s; no blocking wait | `CBV2/EngineLoopV2.swift:3202-3206`, `:354` |
| `enqueue` does not wake the loop; a new request waits for the next tick | `CBV2/EngineLoopV2.swift:2123-2130` |

## 4. Hooks and the idle hook site

No public per-step or idle callback exists. The only callback is
`onStepWedge`, from the watchdog thread (`CBV2/EngineV2.swift:213-216`).
`onEngineQueueSync`, which runs work on the engine queue when quiescent, is
internal (`CBV2/EngineLoopV2.swift:2023-2033`).

The site for a minimal idle hook is the idle branch, just before
`scheduleIdleRecheck()` at `CBV2/EngineLoopV2.swift:3131`. There the code
holds: on the engine queue; `inFlight` is nil, the previous step finalized and
read back (`:3094-3099`, `:5002`); cancellations applied (`:2948-2949`); no
work queued; eager caches unbound and idle paged segments released
(`:3116-3123`); no `eval` or `synchronize` in `:3115-3132`.

## 5. Qwen3.5 under EngineV2

`Qwen35TextModel` and `Qwen35Model` conform to the recurrent, positioned and
MTP CBv2 protocols (`Libraries/MLXLLM/Models/Qwen35.swift:2264-2452`,
`:2650-2772`). Capabilities include `supportsPagedKV` and
`requiresNativePagedKV` (`:229-242`); a paged backend then needs
`segmentSizeBytes` and `layerDTypes`, while a contiguous backend passes the
gate (`CBV2/EngineV2.swift:1151-1164`). MTP is off by default: `mtpDrafter`
nil and `CBv2MTPConfig.enabled` false (`CBV2/EngineV2.swift:289`,
`CBV2/MTP/MTPContractsV2.swift:589-590`). The model's own MTP head attaches
only when `_qwen35MTPEnabled` is set, default false (`Qwen35.swift:2074`,
`Libraries/MLXLLM/Models/Qwen35MTP.swift:19`). `qwen3_5` is registered in
both the LLM and VLM factories (`Libraries/MLXLLM/LLMModelFactory.swift:90`,
`Libraries/MLXVLM/VLMModelFactory.swift:96`).

## 6. Memory

| Item | Default | Citation |
|---|---|---|
| Concurrent requests, batched tokens per step, prefill chunk, waiting queue | 4, 2,048, 512, 64 | `CBV2/CBv2Contracts.swift:903-910` |
| Prefix cache | off (`enablePrefixCache` false) | `CBV2/CBv2Contracts.swift:903-910`; `CBV2/EngineV2.swift:163-167` |
| Paged pool | page 16, float16, chunk 512, nominal max sequence 8,192; `capacityBytes` set by the caller | `CBV2/Paged/PagedKVPool.swift:116-133` |
| Paged slab commitment | at first admission, not at construction | `CBV2/Paged/PagedKVBackend.swift:105` |
| Contiguous backend | `bytesCapacity` budget, rows allocate lazily | `CBV2/SequenceKV/ContiguousKVBackend.swift:12-46` |

## 7. MLX evaluation on the engine path

Readback evaluates at `CBV2/EngineLoopV2.swift:5002`; launches use
`asyncEval`. Fault and publication paths call `Stream.gpu.synchronize()`
(`:3488-3499`, `:5961`). The engine creates no private stream. External MLX
evaluation is documented to go through the engine queue so it "never races a
live step's graph build on another thread" (`:2023-2026`). A training step on
another thread would share the default GPU stream; whether MLX isolates
streams per thread is not in this tree.

## Not found

1. A public idle or per-step hook.
2. A production factory building EngineV2 with Qwen3.5 in this tree.
3. Whether uli's loader resolves `qwen3_5` to the LLM or the VLM class.
4. Pass status of the Qwen3.5 EngineV2 tests; none were run.
