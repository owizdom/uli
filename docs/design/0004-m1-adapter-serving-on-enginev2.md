# Design 0004: M1, adapter serving on EngineV2

> Last updated: 2026-10-29

Status: Approved by the approver, 2026-10-29, and implemented; M1 closed the same day ([M1 close](../reports/2026-10-29-m1-close.md)). Section 10 records eight amendments made during M1. The approver's answers to section 14's questions: A2 runs a pilot first; A1 is graded on the saved round-2 adapter plus a 200-micro-step equivalence check instead of an overnight retrain (section 8.1); the training floor started at 1 GiB free and was dropped (amendment 3).

How the uli node moves from its M0 loop to Darkbloom's production engine,
EngineV2, and serves several adapters side by side while it trains in the
gaps. It decides the driver, patch `0003`, per-request adapters in a batch,
the adapter store and file format, HTTP, memory safety and the M1
measurements. It meets [spec 0001](../specs/0001-uli-v1.md) goals G7 and G8
and milestone M1: A4 passes, and the M0 tests pass again on EngineV2.

Evidence read for it: the three M1 scout reports
([A, EngineV2](../reports/2026-10-29-m1-scout-a-enginev2.md),
[B, adapters](../reports/2026-10-29-m1-scout-b-adapters.md),
[C, node](../reports/2026-10-29-m1-scout-c-node.md)), the
[M0 close](../reports/2026-10-28-m0-close.md), and designs
[0001](0001-node-m0-seams.md), [0002](0002-measurement-and-evidence.md) and
[0003](0003-layer-granular-stepping.md). Every citation a decision rests on
was re-read in the vendored code. In this page `CBV2` is
`vendor/mlx-swift-lm/Libraries/MLXLMCommon/ContinuousBatchingV2`, and
`QWEN` is `vendor/mlx-swift-lm/Libraries/MLXLLM/Models/Qwen35.swift`.
Nothing here reads or copies Layr-Labs/d-inference (spec 0001, section 4.7).

## Decisions in brief

| # | Question | Decision |
|---|---|---|
| 1 | Driver | New `EngineScheduler` in `ULINode` builds one EngineV2 over the resident base: contiguous KV backend, greedy-capable `CBv2DefaultSampler`, text detokenizer, no MTP, no prefix cache, at most one prompt row per step. The M0 `Scheduler` stays, frozen, for `uli-bench --engine m0` |
| 2 | Patch `0003` | A `CBv2LoopObserver` passed to `EngineV2.init`. The loop calls `engineDidBecomeIdle()` in its idle branch, and brackets every target forward with the batch's request ids in row order. One training piece per idle call; a call that ran work makes the loop step again at once |
| 3 | Adapters per row | The observer's row list binds an adapter slot per row before each forward. Each wrapped layer adds the low-rank term per distinct adapter over that adapter's rows. Base rows return the base output untouched. At most 4 distinct adapters are outstanding; a request for a fifth waits in uli's queue |
| 4 | Prefix cache | Off in M1, engine-wide and per request. The rule for turning it on later is a salt of adapter id plus content hash. Adapters still training cannot be served, so no cached KV can hold a moving adapter |
| 5 | Adapter store | A directory per adapter: the M0 safetensors file plus an `adapter.json` sidecar with rank, scale, targets, base identity and sha256. LRU in memory (4 resident) and on disk; disk eviction only removes adapters the hub can re-supply. Export writes upstream `LoRAContainer`'s layout for A4 |
| 6 | HTTP | New `uli-node` executable reusing `MLXLMServer`'s public `MLXServerEngine` protocol and router. `model` is `<base>` or `<base>:<adapter-id>`. Localhost only, no auth, no jobs API |
| 7 | Memory | A training gate before every piece: MLX headroom (M0's rule), system pressure normal, at least 1 GiB free, and no swap-outs in the last 10 s. A fixed KV budget of 768 MiB keeps the process near 8.4 GB of 16 GiB |
| 8 | Measurement | `uli-bench --engine v2` reruns A1, A2 at 0.5 requests per second, and A3. A4, A5 and A6 run as tests. Bundles record the engine and its configuration. The mlx pin gap is not measured: its fix is unreachable on this Mac and on uli's build |

## 1. The EngineV2 driver

### 1.1 Construction

`EngineScheduler.init(base:bank:store:config:gate:)` builds the engine once,
the way the package's MIT benchmark driver does in
`vendor/mlx-swift-lm/Sources/BenchCBv2Core/BenchCBv2RealModel.swift`
(`makeV2Engine`, `v2Hooks`). It is written fresh from that file and the
public `EngineV2` API.

| Argument | Value | Why |
|---|---|---|
| `model` | `CBv2SteppableLanguageModelAdapter(base.model)` | The package's own wrapper. Its recurrent `forward(tokens:caches:recurrentState:)` is the path Qwen3.5 takes (`CBV2/SteppableAdapterV2.swift`) |
| `layerKinds` | `cbv2LayerKinds` of the loaded model | Qwen3.5 lists only its full-attention layers, 8 of 32 for this artifact (`QWEN`, `Qwen35TextConfiguration.cbv2LayerKinds`; config `full_attention_interval` 4) |
| `backend` | `CBv2ContiguousKVBackend(config: .init(bytesCapacity: 768 << 20, kvDType: .bfloat16))` | See 1.2 |
| `cacheProvider` | `CBv2LayerCacheBank(caches: model.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) })` | The contiguous pairing used by `makeV2Engine` and by the package's Qwen3.5 tests (`Tests/MLXLMTests/Qwen35PagedExecutionTests.swift`, `engine(_:paged:chunk:)`) |
| `sampler` | `CBv2DefaultSampler()` | The production sampler. It takes an all-greedy argmax path when every row asks for it (`CBV2/DefaultSamplerV2.swift`). Every uli request sets `temperature` 0 unless HTTP asks otherwise, because `CBv2SamplingParams` defaults to 1.0 |
| `detokenizerFactory` | `CBv2TextDetokenizerFactory(tokenizer: base.tokenizer)` | The only way the tokenizer enters the engine (`CBV2/DetokenizerBridgeV2.swift`) |
| `schedulerConfig` | `maxConcurrentRequests` 4, `maxBatchedTokensPerStep` 2,048, `prefillChunkSize` 512, `maxWaiting` 64, `enablePrefixCache` false, then `maxPrefillRowsPerStep = 1` | Package defaults (`CBV2/CBv2Contracts.swift`, `CBv2SchedulerConfig.init`) except the last, which section 3.4 explains |
| `loopConfig` | `CBv2EngineLoopConfig()` | Defaults: `idleRecheckInterval` 0.001 s, `stepTimeout` 30 s, `shutdownTimeout` 10 s (`CBV2/EngineLoopV2.swift`, `CBv2EngineLoopConfig.init`) |
| `mtpDrafter`, `mtpConfig` | `nil`, `CBv2MTPConfig()` | MTP stays off: no drafter, config disabled, and the model's own head attaches only when `_qwen35MTPEnabled` is set ([scout A](../reports/2026-10-29-m1-scout-a-enginev2.md), section 5). Spec 0001 non-goal 6 |
| `loopObserver` | uli's observer (section 2) | New in patch `0003` |
| everything else | defaults | No process memory owner, no native tracking, no hybrid or complete prefix cache |

### 1.2 Contiguous backend, not paged

1. Qwen3.5 declares `requiresNativePagedKV` (`QWEN`,
   `Qwen35TextConfiguration.cbv2Capabilities`). A paged backend then needs a
   `segmentSizeBytes` and probed `layerDTypes`, or `EngineV2.init` stops the
   process (`CBV2/EngineV2.swift`, `backendCapabilityViolation`). The
   contiguous backend passes that gate with no probe.
2. Paged storage pays off through page-level prefix sharing, which M1 turns
   off (section 4).
3. KV is small. Each full-attention layer stores 4 KV heads of dimension 256
   for keys and values in bfloat16: 4 KiB per token per layer, 32 KiB per
   token over 8 layers. A 264-token A2 request holds 8.4 MiB of KV.
4. The comment above the paged branch of `makeV2Engine` says Qwen3.5 refuses
   paged KV, but the code sets `supportsPagedKV` true. The contiguous path
   avoids depending on which of the two is current.

Whether the Darkbloom fleet serves Qwen3.5 on the paged backend cannot be
checked without reading d-inference. G8 asks for transferable measurements,
so this is open question 2.

### 1.3 Base loading

`BaseModel.load` already loads through `LLMModelFactory`, never the VLM
factory (`node/Sources/ULINode/BaseModel.swift`). The artifact's
`config.json` has `model_type` `qwen3_5`, which the LLM registry maps to
`Qwen35Model` (`vendor/mlx-swift-lm/Libraries/MLXLLM/LLMModelFactory.swift`).
`Qwen35Model` forwards `cbv2LayerKinds`, `newCacheV2`, `cbv2Capabilities`
and the recurrent CBv2 forward protocols to its `languageModel` (`QWEN`,
extensions of `Qwen35Model`). The tiny test model is a `Qwen35TextModel`,
which conforms directly. The driver accepts exactly these two classes and
throws `ULIError.invalidConfig` for any other model.

`AdapterBank.init` wraps the target linears before the engine exists, so
the engine's forward runs through uli's layers. The four fused gated-delta
input projections stay unwrapped and keep their fused serving path
([scout B](../reports/2026-10-29-m1-scout-b-adapters.md), section 5).

### 1.4 Submission, streaming, cancel, shutdown

| Operation | Behavior |
|---|---|
| `submit(_ request: InferenceRequest) -> CompletionHandle` | Validates the adapter (section 3.5), pins it in the store, increments the outstanding count, then calls `EngineV2.submit` with `CBv2Request(id: CBv2RequestID(request.id), promptTokens:, sampling: temperature 0, maxTokens:, stopTokens:, prefixCacheEnabled: false)`. A consumer task reads the event stream into the handle |
| `stream(_ request:) -> AsyncThrowingStream<GenerationEvent, Error>` | Same path, for HTTP; yields token and text deltas, then one finished event |
| `Completion.tokens` | The raw `tokens` of each `.delta`, cut at the first token in `stopTokens`, which is not included (design 0001, amendment 4). The engine may report the stop token itself (`CBV2/CBv2Contracts.swift`, `CBv2Event`) |
| Timing | `enqueuedNanos` is read just before `EngineV2.submit`; `firstTokenNanos` when the consumer receives the first non-empty `.delta`. Both are `DispatchTime` uptime, the same boundary M0 measured at. The engine's own `usage.timing.firstTokenNanos` is recorded beside it for diagnosis |
| `cancel(_ id: UInt64)` | `EngineV2.cancel`, applied at the next step boundary ([scout A](../reports/2026-10-29-m1-scout-a-enginev2.md), section 1). The handle fails with `ULIError.cancelled` |
| `stop() async` | Stops training (the next idle call refuses), awaits `EngineV2.shutdown()`, which drains running requests and cancels waiting ones with a 10 s bound, fails pending handles, then unpins every adapter. `submit` after `stop` fails at once |
| Errors from `EngineV2.submit` | Capacity, full queue, shutdown and duplicate ids throw (`CBV2/EngineV2.swift`, `submit`). The handle fails with `ULIError.engineRefused(String)`, and the outstanding count and pin are released |

`InferenceRequest.id` must be unique among live requests, because EngineV2
rejects a duplicate live id. M0's `Scheduler` did not require this; it is a
change to a shipped contract, recorded in section 10.

### 1.5 What replaces the M0 Scheduler

`EngineScheduler` replaces `Scheduler` as the node's serving loop.
Both conform to a new protocol, `ServingScheduler`, which holds exactly the
members `uli-bench` and the acceptance tests call today ([scout C](../reports/2026-10-29-m1-scout-c-node.md), section 5).
The M0 `Scheduler` stays in the package, frozen: no new features, and its
tests keep running. It backs `uli-bench --engine m0`, so M0 and M1 numbers
can be produced from one binary, and it is the fallback of pre-mortem rank 5
in spec 0001. Whether to delete it after M1 closes is open question 5.

## 2. Patch 0003: the loop observer

### 2.1 Interface

Patch `0003` adds one public protocol to `MLXLMCommon`, one `EngineV2.init`
parameter with a `nil` default, and one counter. MIT code against the pin.

```swift
/// Observes the EngineV2 loop. Every call runs on the engine queue, in loop
/// order, never concurrently with a step (design 0004).
public protocol CBv2LoopObserver: AnyObject, Sendable {
    /// The loop is idle: no waiting or running request, no step in flight,
    /// cancellations applied, not draining. Returns true when it ran work;
    /// the loop then schedules its next step at once instead of after
    /// `idleRecheckInterval`.
    func engineDidBecomeIdle() -> Bool
    /// A target forward is about to be built; `rows` are the requests of its
    /// batch rows, in row order (row i of the forward's inputs is rows[i]).
    func targetForwardWillBegin(rows: [CBv2RequestID])
    /// That forward's graph is built. Called before any other forward begins.
    func targetForwardDidEnd()
}

// EngineV2.init gains, last: loopObserver: (any CBv2LoopObserver)? = nil
// EngineV2 gains:
/// Forwards that reached `checkedModelForward` outside a
/// `targetForwardWillBegin`/`DidEnd` bracket since construction.
public var untargetedForwardCount: Int { get }
```

The observer is fixed at construction, so no lock guards it.

### 2.2 Sites

| Call | Site | Why there |
|---|---|---|
| `engineDidBecomeIdle()` | `EngineLoopV2.engineStep`, inside `guard scheduler.hasWork else { ... }`, after the `if draining { ... }` block and in place of the final `scheduleIdleRecheck()`: when the observer exists, the loop is `running` and not `draining`, call it; on true call `scheduleNextStep()`, else `scheduleIdleRecheck()` | Scout A's site, re-read: the previous step is finalized (`inFlight` was cleared above), cancellations ran at the top of the step, eager caches dropped their rows, gauges were published, and no `eval` runs in the branch |
| `targetForwardWillBegin(rows: ids)` and `targetForwardDidEnd()` (in a `defer`) | `EngineLoopV2.targetForward` in `CBV2/EngineLoopV2+Qwen4Positions.swift`, around its body | Every Qwen3.5 target forward passes here with its row ids. Decode reaches it through `decodeLogits`; solo prefill, packed prefill and multimodal chunks reach it because Qwen3.5 has a recurrent state spec (`CBV2/EngineLoopV2.swift`, `executeMixed`, `multimodalChunkForward`) |
| `untargetedForwardCount += 1` | `EngineLoopV2.checkedModelForward`, when no bracket is open | Proves no forward escaped the bracket; section 3.6 makes the node fail closed on it |

Forwards that skip `targetForward` exist: `prefillOutput` for models without
recurrent state, the teacher-forced scoring path, and the MTP round paths
(`CBV2/MTP/EngineLoopV2+MTPExecution.swift`). With Qwen3.5, MTP off and no
teacher scoring, none of them runs. The counter checks that claim on every
run instead of trusting it.

### 2.3 Training on the engine queue

The node's observer runs at most one training piece per idle call: it calls
`Trainer.advance(shouldYield: { true })`. Design 0003, amendment 1, makes
`advance` run exactly one piece before it can yield, so the piece machinery
(sublayer pieces, the update piece, discard on detach) carries over
unchanged.

```mermaid
sequenceDiagram
  participant C as caller thread
  participant Q as engine queue
  participant T as uli training thread
  Q->>Q: engineStep: no work, not draining
  Q->>T: engineDidBecomeIdle: gate passes, run one piece
  C->>Q: submit R (engineQueue.async, queued behind the piece)
  T-->>Q: piece done, return true
  Q->>Q: scheduleNextStep (async, queued after R's enqueue)
  Q->>Q: enqueue R runs first (FIFO)
  Q->>Q: engineStep: R has work, plan, forward
```

How a request that arrives mid-piece is noticed: it is not polled. The
engine queue is serial and FIFO for `async` blocks. `EngineV2.submit`
places R's enqueue block on that queue while the piece runs
(`EngineLoopV2.enqueue`). A call that ran a piece returns true, so the loop
appends its next step with `scheduleNextStep()`, behind R's block. That
step sees R. `shouldYield` therefore needs no arrival flag, and the 1 ms
idle poll never delays R.

The observer also refuses to start a piece while the node has any
outstanding request: one submitted and not yet finished, including one
whose enqueue block has not run yet. The count is kept by
`EngineScheduler.submit` under a lock that a piece never holds. This closes
the window between the loop's idle check and a submit that raced it.

Worst-case added wait for a new request: one piece, plus the return from
the training thread, plus one queue hop. With no piece running, the wait is
the engine's own idle poll, at most `idleRecheckInterval` (0.001 s), which
the no-job baseline pays as well. A2's longest-piece bound (spec 0001, A2)
is therefore the right bound on EngineV2 too.

### 2.4 The training thread

The engine queue hands each piece to one uli thread created with a 16 MiB
stack, as M0's loop thread was (`node/Sources/ULINode/Scheduler.swift`,
`Scheduler.start`), and blocks until the piece returns. Every M0 piece
measurement ran on such a thread. A GCD worker thread has a 512 KiB stack
[INFERENCE: Apple's documented default for secondary threads, not stated in
this tree]. The handoff costs two semaphore operations per piece. MLX uses
one global default stream unless a task-local override is set
(`vendor/mlx-swift/Source/MLX/Stream.swift`, `Stream.defaultStream`), and
the engine sets none, so the piece and the engine share a stream. They never
run at once, because the engine queue is blocked for the piece's duration.

### 2.5 What the idle call may do, and what it refuses

May:

1. Run one piece of the attached trainer, including the update piece and its
   `AdapterBank.replace`.
2. Discard the suspended micro-step of a detached or replaced trainer
   (design 0003, amendments 5 and 10).
3. Evaluate the arrays it builds, and toggle training mode on the model.

Must, before returning:

1. Leave the model in eval mode.
2. Leave no adapter binding in place (the bank's binding is `nil`).
3. Leave no unevaluated array that a later engine step reads.

Must not:

1. Call any `EngineV2` API: `submit`, `cancel`, `shutdown` or the internal
   queue-sync helpers, which would deadlock or reorder the loop.
2. Block on anything but its own training thread, or hold a lock that
   `EngineScheduler.submit` takes.

Refuses, returning false without running anything, when:

| Condition | Checked by |
|---|---|
| Draining or shutting down, or not running | The patch, before the call |
| `stop()` was requested | The observer |
| No trainer, or the trainer is finished | The observer |
| Any outstanding request | The observer (2.3) |
| The training gate refuses (memory headroom, system pressure, low free memory, recent swap-outs, or an unreadable probe) | The observer, through `TrainingGate` (section 7) |

A refused call counts one skip with its reason. After a gate refusal, the
next gate check waits at least 50 ms, as M0's loop did, so the probe costs
stay negligible.

## 3. Per-request adapters in a batch

### 3.1 Where the row order comes from

EngineV2 has no per-row adapter channel. Its forward arguments carry tokens,
caches and per-row recurrent transactions, and none of them names a
request (`CBV2/RecurrentStateV2.swift`, `CBv2RecurrentStateEvaluation`
has no public id). Patch `0003`'s bracket supplies the ids, in row order,
before each forward is built. Row i of the forward's input batch is
`rows[i]`.

The observer maps each id to the adapter of its `InferenceRequest`
(recorded by `submit`), and binds the bank for that one forward:

```swift
// AdapterBank, internal seam
func bindRows(_ adapters: [AdapterID?]) throws   // before the forward
func clearRows()                                 // after it
func takeRowFault() -> Bool                      // true once after a mismatch
```

`bindRows` resolves each distinct adapter to its arrays and scale once,
builds one row-index array per distinct adapter, and stores them in the
binding. The 152 wrapped layers then read the precomputed binding; none
builds index arrays itself.

Binding at graph-build time is enough. Every wrapped layer reads the binding
when its `callAsFunction` runs, which is while the forward's graph is built
inside the bracket. The arrays it captures stay alive in the graph until the
engine evaluates it, even if the bank later swaps them. Chained decode
builds step N+1 inside its own bracket, so it binds its own rows.

### 3.2 The low-rank term per distinct adapter

For an input `x` of shape `[B, L, in]` with `B == rows.count`, and base
output `y`:

1. A row whose adapter is `nil` gets `y[r]`, the base output, bit for bit.
   No term is computed or added for it.
2. For each distinct adapter k with rows `R_k` and arrays `A_k` `[in, r]`,
   `B_k` `[r, out]` and scale `s_k`: gather `x_k = x[R_k]`, compute
   `t_k = (s_k * ((x_k @ A_k) @ B_k)).asType(y.dtype)`, and set the output
   rows `R_k` to `y[R_k] + t_k`. This is M0's formula
   (`node/Sources/ULINode/AdapterLayer.swift`, `addLowRank`) and upstream
   `QLoRALinear`'s
   (`vendor/mlx-swift-lm/Libraries/MLXLMCommon/Adapters/LoRA/LoRA+Layers.swift`).
3. When one adapter owns every row, the gather is skipped and the term is
   computed over `x` directly, which is exactly M0's single binding.
4. When every row is base, the layer returns `y` itself.
5. The output is a new array; `y` is never mutated in place. MLXArray is a
   reference type, and in-place subscript assignment would also change `y`.

Upstream `QLoRALinear` casts `x` to the scales' dtype before the base call,
and uli does not ([scout B](../reports/2026-10-29-m1-scout-b-adapters.md),
section 4). For this artifact the scales are bfloat16 (read from the
`language_model.model.layers.3.self_attn.q_proj.scales` header in
`model-00001-of-00002.safetensors`), the same dtype as the activations
[INFERENCE: the embedding output is bfloat16], so the cast is a no-op.
A4 is the check.

Training keeps M0's single binding (`AdapterBank.withBound`), which sets the
binding for every row. Training pieces and serving forwards never overlap
(section 2.4), and the bank holds at most one binding at a time.

Design 0001 invariant 2 ("with no active adapter, a wrapped layer returns
exactly its base output") holds per row. Spec 0001 A5 compares tokens, which
a bit-identical base row guarantees whatever the batch holds, provided the
base path itself is batch-invariant (section 9, invariant N-3).

### 3.3 The cap of four distinct adapters

`EngineSchedulerConfig.maxAdaptersPerBatch` defaults to 4 (spec 0001,
section 4.4). The cap applies to requests the node has handed to EngineV2,
not only to one step, because any outstanding request can share a step.
`submit` hands a request to the engine at once when its adapter is `nil`,
already outstanding, or one of fewer than 4 distinct outstanding adapters.
Otherwise the request waits in uli's own FIFO queue. When an adapter's last
outstanding request finishes, the oldest waiting request whose adapter now
fits is submitted. Base requests never wait for the cap. A waiting request
counts as outstanding for the training check in 2.3.

With the default `maxConcurrentRequests` of 4, a step cannot hold more than
4 adapters anyway; the cap matters when that value is raised.

### 3.4 Packed prefill cohorts

`maxPrefillRowsPerStep = 1` gives at most one prompt row per step
(`CBV2/SchedulerV2.swift`, `admitsPromptRow`), so EngineV2 never forms an
equal-length `[B, L]` cohort. Every M1 prefill forward is `[1, chunk]`, and
every decode forward is `[B, 1]`. The cost is TTFT when two prompts arrive
in the same step; at 0.5 requests per second this is rare. The wrapped
layer still handles `[B, L]` with `B == rows.count`, and a unit test covers
it, so lifting the setting later needs no layer change.

### 3.5 Which adapters a request may name

A request may name an adapter that is in the store and not attached to a
trainer. Naming the trainer's adapter fails with
`ULIError.adapterNotServable`. Naming an unknown adapter fails with
`ULIError.unknownAdapter`. The store loads a non-resident adapter before the
request is handed to the engine; loading evaluates arrays, so it runs on the
training thread through the next idle call, or on the caller's thread before
the engine starts.

### 3.6 Failing closed

1. If a wrapped layer sees `x.dim(0) != rows.count`, it returns the base
   output for every row and sets the binding's fault flag. At
   `targetForwardDidEnd` the observer reads `takeRowFault()`, cancels every
   adapter row of that forward, and fails their handles with
   `ULIError.adapterRowMismatch`. Base rows continue.
2. If `untargetedForwardCount` ever rises above 0, the node fails every
   outstanding adapter request with `adapterRowMismatch` and refuses new
   adapter requests until restart. Base serving continues, because an
   unbracketed forward computes the base output for every row.

## 4. Prefix cache and adapters

Rule for M1: the prefix cache is off. `enablePrefixCache` is false, no
prefix cache, hybrid cache or complete cache is passed to `EngineV2.init`,
and every request sets `prefixCacheEnabled` false.

The block hash has no adapter input
([scout B](../reports/2026-10-29-m1-scout-b-adapters.md), section 6), and
wrapped k and v projections write KV directly, so sharing across adapters
would serve one adapter's KV to another. M1 does not need the cache: A2's
prompts are distinct, and Qwen3.5's recurrent state makes prefix reuse a
checkpoint problem, not only a KV one.

When the cache is turned on later, an adapter request carries
`cacheSalt = "uli/<adapter-id>@<sha256 of adapter.safetensors>"` and a base
request carries `nil`. The salt replaces the first block's scope
(`CBV2/PrefixCacheV2.swift`), so different adapters, and two versions of
one adapter, never share a block.

Training state needs no invalidation rule. An adapter attached to a trainer
cannot be served (3.5), so no cached KV can be computed from arrays that
later change. A finished adapter is saved with a new sha256, which is a new
salt.

## 5. The adapter store

### 5.1 Layout and file format

The store lives at `~/.uli/node/adapters/`. Each adapter is a directory
named by its id. Ids match `^[a-z0-9][a-z0-9._-]{0,63}$`; anything else fails
with `ULIError.invalidAdapterID`, so an id from HTTP can never name a path
outside the store.

| File | Contents |
|---|---|
| `adapter.safetensors` | M0's file unchanged: float32 arrays keyed `layers.<i>.<target>.lora_a` `[in, rank]` and `.lora_b` `[rank, out]`, where i is the decoder layer index and target is one of `AdapterConfig.targets` (`node/Sources/ULINode/AdapterBank.swift`, `save`) |
| `adapter.json` | The sidecar below |

| Sidecar field | Type and value |
|---|---|
| `format` | `"uli-adapter"` |
| `version` | `1` |
| `id` | the directory name |
| `rank`, `scale`, `targets` | `AdapterConfig` as trained: 8, 10.0, the eight `AdapterConfig.v1Targets` keys for v1 |
| `dtype` | `"float32"` |
| `base` | `{ "artifact": "EigenLabs/Qwen3.5-9B-MLX-4bit-mtp", "revision": "556dcba57d", "weightHash": "<sha256>" }`, the same identity design 0002's `metadata.json` records |
| `sha256`, `bytes` | of `adapter.safetensors` |
| `origin` | `"local"` (trained or imported on this node) or `"hub"` (fetched; M2) |
| `createdAt` | RFC 3339 time |
| `source` | optional: job id, commit, evidence bundle |

Loading validates, in order: format and version; the sha256 and byte count;
`base` equal to the resident base's identity; key set and shapes against the
bank's sites (the check `AdapterBank.load` already makes); and every value
finite. Each failure throws `ULIError.adapterFile` with the failed check in
its message. An M0 file without a sidecar imports through
`importFile(_:id:config:)`, which writes the sidecar.

The format becomes a `docs/reference/` page written by the track that
implements it (design 0001, amendment 6), with every row citing the code.

### 5.2 LRU in memory and on disk

| Tier | Default cap | Eviction |
|---|---|---|
| Memory (arrays in the `AdapterBank`) | `maxResident` 5 adapters (amendment 4), about 65 MB each [INFERENCE: one third of the 196.6 MB of adapter plus AdamW state implied by the [M0 close](../reports/2026-10-28-m0-close.md) A3 margin] | Least recently released first. An adapter with an outstanding request is pinned and never evicted. If every resident adapter is pinned, `acquire` throws `ULIError.adapterCacheFull`. `maxResident` below `maxAdaptersPerBatch` plus one is refused at construction (amendment 4) |
| Disk (`~/.uli/node/adapters/`) | `maxDiskBytes` 4 GiB | Least recently used first, among adapters with `origin` `"hub"` only. A `"local"` adapter has no other copy until M2, so it is never evicted; an import that would exceed the cap with only local adapters left throws `ULIError.adapterStoreFull` |

Evicting from memory never touches disk. In M1 nothing has origin `"hub"`,
so disk eviction is exercised only by tests; M2 adds the fetch that refills
it.

### 5.3 Export for A4

`AdapterStore.exportLoRAContainer(_:to:)` writes the layout
`LoRAContainer.from(directory:)` reads
(`vendor/mlx-swift-lm/Libraries/MLXLMCommon/Adapters/LoRA/LoRAContainer.swift`):

| File | Contents |
|---|---|
| `adapter_config.json` | `{"num_layers": <decoder layer count>, "fine_tune_type": "lora", "lora_parameters": {"rank": 8, "scale": 10.0, "dropout": 0.0, "keys": <the sidecar's targets>}}` |
| `adapters.safetensors` | The same arrays, each keyed by the wrapped layer's full module path from the model root, plus `.lora_a` or `.lora_b`: for `Qwen35Model`, `language_model.model.layers.<i>.<target>.lora_a`, matching the checkpoint's own key prefix. The path is read from the model's `namedModules()` at export, never hard-coded |

`num_layers` is the full layer count because `LoRAContainer.load` wraps only
`loraLayers.suffix(numLayers)`; its default is 16. Upstream's
`replaceLayers` wraps a key only in layers that have it, so attention keys
land in the 8 attention layers and `linear_attn.out_proj` in the other 24,
exactly uli's sites. `load` then updates with `.noUnusedKeys`, so a wrong
path fails loudly.

## 6. HTTP: the uli-node executable

`uli-node` is a new executable target in `node/Package.swift`. It depends on
`ULINode`, `ULIMeasure` and `MLXLMServer`; the `ULINode` library does not
depend on `MLXLMServer`.

It reuses `MLXLMServer` because the protocol, the OpenAI service and the
router are public, and Hummingbird 2.28.0 is already in uli's lock file
([scout C](../reports/2026-10-29-m1-scout-c-node.md), sections 1 and 2).
`uli-node` implements `MLXServerEngine` over `EngineScheduler.stream`; it
does not use `MLXModelContainerEngine`, the single-request engine the
package ships. The cost is a larger build: `MLXLMServer` pulls `MLXVLM`,
`MLXEmbedders` and the HuggingFace products into the executable.

| Concern | M1 behavior |
|---|---|
| Naming | `model` is `<base-id>` or `<base-id>:<adapter-id>` (spec 0001, section 4.5). `<base-id>` defaults to the artifact name and is set with `--base-id` |
| Routes | `POST /v1/chat/completions` (non-streaming and SSE), `GET /v1/models` (the base and every stored adapter), `GET /health`. Other `MLXLMServer` routes answer with an error from the engine |
| Prompt | `applyTemplate` uses the base tokenizer's chat template, as `A1Prompts` does |
| Sampling | `temperature` (default 0), `top_p`, `max_tokens`, `seed` map onto `CBv2SamplingParams` |
| Refusals | Unknown base or adapter: 404. Invalid adapter id: 400. Adapter attached to a trainer: 409. Tools, images or logprobs: 400. Engine capacity: 429 |
| Binding | `127.0.0.1` by default. No auth, no jobs API, no hub registration (M2) |
| Adapters | Served from the store at `~/.uli/node/adapters/`; `uli-node import-adapter <file> --id <id>` imports an M0 file with the v1 config |

Training is driven in process by `uli-bench` and the tests in M1. HTTP
training jobs arrive with the hub in M2.

If `MLXLMServer` fails to build against uli's pins, the fallback is a direct
Hummingbird router with the three routes above (pre-mortem rank 6).

## 7. Training safety and memory

### 7.1 The training gate

`TrainingGate.check()` runs before every piece and returns `nil` (train) or
a reason. Readings come from `ULIMeasure`'s `SystemProbe`
(`node/Sources/ULIMeasure/System.swift`: `vmSnapshot`, `memoryPressure`),
so `ULINode` gains a dependency on `ULIMeasure`, which depends only on MLX.

| Reason | Refuses when | Default |
|---|---|---|
| `mlxHeadroom` | MLX active memory plus headroom is not under `Memory.memoryLimit` | headroom 1.5 GB, M0's rule (`Scheduler.defaultHeadroomBytes`) |
| `pressure` | `kern.memorystatus_vm_pressure_level` is not 1 (normal) | warning (2) and critical (4) refuse |
| `lowFree` | free bytes below the minimum | `minFreeBytes` 1 GiB |
| `swapping` | the swap-out counter rose within the quiet window | `swapQuietSeconds` 10 |
| `unreadable` | any reading is unavailable | always refuses |

Why these: both passing A2 runs started with at least 3.6 GiB free and swapped
nothing out; the failing run had under 0.2 GiB free and swapped gigabytes,
and its longest piece reached 0.83 s ([M0 close](../reports/2026-10-28-m0-close.md)).
1 GiB sits between them. Free bytes on macOS exclude reclaimable file cache,
so a healthy machine can read low; the skip counts per reason make that
visible in every bundle (pre-mortem rank 5). Serving is never gated by uli;
EngineV2's admission bounds it.

### 7.2 The memory budget on 16 GiB

| Item | Bytes | Source |
|---|---|---|
| Base weights | 6.09 GB | spec 0001, D4 |
| MLX buffer cache cap | 1 GiB | design 0003, amendment 12; `EngineScheduler.start` sets it as M0 did |
| KV and recurrent state budget | 768 MiB | section 1.1 |
| Training: adapter and AdamW state | about 0.2 GB | M0 A3: 196.6 MB |
| Training peak above serving | 0.276 GB | M0 close, A3 |
| Resident adapters | 4 x about 65 MB | section 5.2 |
| Total | about 8.4 GB | |

The KV budget holds 4 requests of 4,096 tokens: 4 x 4,096 x 32 KiB = 512 MiB
of KV, plus 4 x 49 MiB of recurrent state (24 gated-delta layers, each a
float32 `[32, 128, 128]` state of 2 MiB and a bfloat16 `[3, 8192]`
convolution state, per `cbv2RecurrentStateSpec` in `QWEN`). Whether the
contiguous backend charges recurrent state against `bytesCapacity` or the
admission ledger alone is not settled [INFERENCE]; the A3 rerun measures the
process either way. Training memory sits outside EngineV2's ledger, and the
gate is what keeps it from crowding the machine.

## 8. Measurement on EngineV2

### 8.1 Runs

| Test | Where | Procedure on EngineV2 |
|---|---|---|
| A1 | `uli-bench a1-grade --engine v2 --adapter FILE` | Grades the saved round-2 adapter (`runs/2026-10-28-a1-learning-2ac7bfcb.adapter.safetensors`, sha256 recorded) as design 0002 grades A1. Grading submits the 500 held-out rows in windows of 8, the base with the label list and the adapter by name (`banking77`) with the query only. About 15 minutes |
| A1e | `uli-bench a1-equivalence --engine v2 --steps 200` | The first 200 micro-steps of A1's training (seed 0, the A1 data order and config) run twice from the same initial adapter: once by calling `Trainer.advance` directly to completion, once through `EngineScheduler` idle calls with no load. The trainer code is the same commit in both. About 30 minutes |
| A2 | `uli-bench a2-serving --engine v2 --rate 0.5` | Design 0002 procedure, four 10-minute arms, base-only requests of 200 prompt tokens and 64 output tokens, spec thresholds unchanged. A pilot of two 2-minute arms runs first (open question 1) |
| A3 | `uli-bench a3-memory --engine v2` and test `A3v2` | Serving only, then serving plus a trainer past one update, through `EngineScheduler`; same thresholds |
| A4 | test `A4`, section 11 | Mixed batches on the node; reference on a separate instance through `LoRAContainer` |
| A5 | tests `A5v2` and `A5b`, section 11 | A5's procedure through `EngineScheduler`, and base rows beside adapter rows |
| A6 | test `N24`, tiny model | A6's procedure through `EngineScheduler` |

All four runs keep the rules of design 0002 (interleaved arms, seeds, sampler
gaps invalidate, thresholds from the spec).

### 8.2 Evidence format changes

| File | Change |
|---|---|
| `metadata.json` | Adds `engine` (`"m0"` or `"enginev2"`) and `engineConfig`: backend and KV bytes, `maxConcurrentRequests`, `prefillChunkSize`, `maxPrefillRowsPerStep`, prefix cache off, `mtpInactiveReason`, `maxAdaptersPerBatch`, the gate thresholds. Patch `0003`'s sha256 is already covered by the per-patch record |
| `events.jsonl.gz` | Request events add `engine_first_token_offset_ns` from `usage.timing.firstTokenNanos`. New `gate_skip` events, one per change of refusal reason, with the reason and readings. New `idle` events, one per second at most, with idle calls, pieces run and skips in that second |
| `summary.json` | Per arm: idle calls, pieces run, skips by reason, idle fraction (share of arm time with no request outstanding), `untargetedForwardCount` (a run with any value above 0 is invalid), packed prefill groups (must be 0) |

### 8.3 The mlx pin gap

Not measured. The one commit between `mlx-swift` `eedca444` and `4926d3d9`
bumps `mlx` to `31f550af`, which fixes the JIT instantiation of the
head-dim split attention kernel for GPUs with neural accelerators
(`vendor/mlx-swift/Source/Cmlx/mlx`, `git show 31f550af`). Two facts make it
unreachable here. `is_nax_available()` requires architecture generation 17
or later (`mlx/backend/metal/device.cpp`), and the development Mac is an M1
Pro. uli also ships a precompiled `mlx.metallib` (`scripts/bootstrap.sh`),
and the commit message says metallib builds were unaffected. The pin moves
when M3 matches d-inference's build.

## 9. Invariants

Carried from M0, each still checked on EngineV2:

| # | Invariant | Test |
|---|---|---|
| M-1 | The base exists once; the trainer adds at most 1.0 GB peak (design 0001, invariant 1; A3) | `A3v2` |
| M-2 | With no adapter bound, a wrapped layer returns exactly its base output (design 0001, invariant 2) | `N11` |
| M-3 | Only the trained adapter's arrays change; base arrays never do (design 0001, invariant 5) | existing `ULINodeTests` |
| M-4 | Serving between pieces leaves training bit-identical (design 0001, invariant 6; design 0003, invariant 4) | `N24` |
| M-5 | A request waiting when a piece ends runs before the next piece (design 0003, invariant 1) | `N21`, A2 |
| M-6 | A discarded micro-step leaves no trace (design 0003, amendments 5, 7, 10) | `N26`, existing `AdvanceTests` |
| M-7 | The stop token is not part of `Completion.tokens` (design 0001, amendment 4) | `N20` |

New in M1:

| # | Invariant | Test |
|---|---|---|
| N-1 | The idle call runs only on an idle, non-draining engine | `N1`, `N5` |
| N-2 | Every target forward is bracketed with its rows in order, and no forward escapes the bracket | `N2`, `N3`, `N6` |
| N-3 | A base row's output in a mixed batch is bit-identical to the base layer's output on that row | `N8`, `N9`, `A5b` |
| N-4 | An adapter row gets M0's low-rank formula for its own adapter, and only that adapter's | `N8`, `N9`, `A4` |
| N-5 | At most one training piece runs per idle call, never while a request is outstanding, never overlapping a step | `N22`, `N23` |
| N-6 | After each idle call the model is in eval mode and no binding remains | `N25` |
| N-7 | At most `maxAdaptersPerBatch` distinct adapters are outstanding; a fifth waits and then completes | `N27` |
| N-8 | An outstanding request's adapter is never evicted | `N16` |
| N-9 | No piece starts while the gate refuses | `N31`, `N32` |
| N-10 | An adapter attached to a trainer cannot be served | `N28` |
| N-11 | MTP is inactive, the prefix cache is off, and no packed cohort forms | `N29` |
| N-12 | A row mismatch or an unbracketed forward fails adapter requests and keeps base requests served | `N12`, `N30` |
| N-13 | An adapter file loads only if its sidecar, hash, base identity, shapes and values check | `N14`, `N15` |
| N-14 | An exported adapter on upstream `LoRAContainer` computes uli's outputs | `N18`, `A4` |

## 10. Seam contract and changes to shipped contracts

Declarations only. Track C2 writes them as stubs that throw
`ULIError.unimplemented`; implementers replace bodies, never signatures.

```swift
// Contract.swift (shared value types)
public enum ULIError {               // new cases, existing ones unchanged
    case invalidConfig(String)
    case invalidAdapterID(String)
    case adapterFile(String)          // message names the failed check
    case adapterNotServable(AdapterID)
    case adapterCacheFull
    case adapterStoreFull
    case adapterRowMismatch
    case engineRefused(String)
    case cancelled
    case stopped
}
public struct InferenceRequest {     // gains, with defaults that keep M0 callers unchanged
    public var temperature: Float    // 0
    public var topP: Float           // 1
}
public enum GenerationEvent: Sendable {
    case delta(tokens: [Int], text: String)
    case finished(Completion, reason: String)
}
public protocol ServingScheduler: AnyObject, Sendable {
    func start()
    func stop() async
    func submit(_ request: InferenceRequest) -> CompletionHandle
    func attach(_ trainer: Trainer)
    func detachJob()
    func detachJobAndWait() async
    var microStepReports: [MicroStepReport] { get }
    var memorySkips: Int { get }
}
extension Scheduler: ServingScheduler {}

// EngineScheduler.swift
public struct EngineSchedulerConfig: Sendable {
    public var kvBytes: Int                    // 768 << 20
    public var maxConcurrentRequests: Int      // 4
    public var prefillChunkSize: Int           // 512
    public var maxWaiting: Int                 // 64
    public var maxAdaptersPerBatch: Int        // 4
    public var trainingHeadroomBytes: Int      // Scheduler.defaultHeadroomBytes
    public var mlxCacheLimitBytes: Int?        // 1 << 30
    public init(...)                           // all defaulted
}
public struct EngineStats: Sendable, Equatable {
    public var idleCalls: Int
    public var piecesRun: Int
    public var forwards: Int
    public var maxDistinctAdaptersInForward: Int
    public var untargetedForwards: Int
    public var packedPrefillGroups: Int
}
public final class EngineScheduler: ServingScheduler, @unchecked Sendable {
    public init(base: BaseModel, bank: AdapterBank, store: AdapterStore?,
                config: EngineSchedulerConfig = .init(), gate: TrainingGate) throws
    public func stream(_ request: InferenceRequest) -> AsyncThrowingStream<GenerationEvent, Error>
    public func cancel(_ id: UInt64)
    public var gateSkips: [TrainingGate.Reason: Int] { get }
    public var stats: EngineStats { get }
}

// TrainingGate.swift
public final class TrainingGate: @unchecked Sendable {
    public enum Reason: String, Sendable, CaseIterable {
        case mlxHeadroom, pressure, lowFree, swapping, unreadable
    }
    public struct Reading: Sendable {
        public var mlxActive: Int, mlxLimit: Int
        public var pressure: Int?, freeBytes: Int?, swapouts: Int?
    }
    public init(headroomBytes: Int = Scheduler.defaultHeadroomBytes,
                minFreeBytes: Int = 1 << 30, swapQuietSeconds: Double = 10,
                now: @escaping @Sendable () -> Double,
                read: @escaping @Sendable () -> Reading)
    public static func live() -> TrainingGate
    public func check() -> Reason?
}

// AdapterStore.swift
public struct BaseIdentity: Sendable, Equatable, Codable {
    public var artifact: String, revision: String, weightHash: String
}
public enum AdapterOrigin: String, Sendable, Codable { case local, hub }
public final class AdapterStore: @unchecked Sendable {
    public init(directory: URL, bank: AdapterBank, base: BaseIdentity,
                maxResident: Int = 5, maxDiskBytes: Int = 4 << 30) throws
    public static func validate(_ id: String) throws -> AdapterID
    public func importFile(_ file: URL, id: AdapterID, config: AdapterConfig,
                           origin: AdapterOrigin = .local) throws
    public func save(_ id: AdapterID, config: AdapterConfig) throws   // from the bank
    public func acquire(_ id: AdapterID) throws                       // load if needed, pin
    public func release(_ id: AdapterID)
    public func exportLoRAContainer(_ id: AdapterID, to directory: URL) throws
    public var storedIDs: [AdapterID] { get }
    public var residentIDs: [AdapterID] { get }
}
```

Changes to contracts already shipped, each deliberate:

1. Design 0001, invariant 3 (`setActive` takes effect on the next forward)
   holds for the M0 `Scheduler` only. `EngineScheduler` never calls
   `setActive`; it binds rows per forward (section 3.1).
2. `InferenceRequest.id` must be unique among live requests on
   `EngineScheduler` (section 1.4).
3. Spec 0001 section 4.2's third branch ("wait on the request queue") becomes
   EngineV2's 1 ms idle poll; nothing blocks.
4. `ULINode` depends on `ULIMeasure` (section 7.1). `ULIMeasure` still has no
   model dependency.
5. `ULIError.invalidConfig` appears in design 0003's status line for the
   parked F11 work; M1 adds it with a `String` payload, and F11 adopts it.

### 10.1 Amendment 1, 2026-10-29: seams the wave 10 tests needed

The test-writers found seams that sections 3, 6 and 11 rely on but section 10
did not list. They were added as stubs on `owizdom/t5-t9-m1-tests` (`ce3c3c0`)
before the red run. Implementers fill their bodies; signatures do not change.

| Seam | Where | Used by |
|---|---|---|
| `bindRows(_:) throws`, `clearRows()`, `takeRowFault() -> Bool`, `hasBinding: Bool` | `AdapterBank`, internal | N8 to N12, N25 |
| `eventLog`, `testPieceHook`, `testIdleEndHook`, `testForceUntargetedForwards(_:)`, `mtpMetricsSnapshot()`, `usage(of:)` | `EngineScheduler`, internal | N19 to N30 |
| `NodeOptions.parse(_:) throws -> NodeOptions` with `host`; `NodeEngine: MLXServerEngine`, `init(scheduler:store:base:baseID:)` | `uli-node`, internal, reached by `@testable import uli_node` | N33 to N38 |
| `uli-node` depends on `MLXLMServer`, `MLXLMCommon`, `Hummingbird`; `ULINodeHTTPTests` on `uli-node`, `MLXLMServer`, `Hummingbird`, `HummingbirdTesting`; `ULIAcceptanceTests` on `MLXLLM` | `node/Package.swift` | T8, T9 |

Stubs that the red run reaches return refusing or empty values instead of
stopping the process: `TrainingGate.live()` and `check()` refuse with
`unreadable`, and the `EngineScheduler` test seams are empty. Two A4
diagnostics are not tested: the node's top-2 logprobs, because requests and
events carry no logprobs, and the count of forwards holding two or more
adapters, because `EngineStats` has no such field. A4 asserts
`maxDistinctAdaptersInForward` at least 2 instead.

### 10.2 Amendment 2, 2026-10-29: N1 and N5 against section 2.3

N1 as first written required `waitingRequests` 0 inside every idle call. That
contradicts section 2.3: an idle call can race a submit whose enqueue block
has not run, `engine.capacity()` counts that submit as waiting
(`EngineV2.swift:61`), and the node's observer, not the patch, refuses in
that window. N1 now requires `activeRequests` 0 in every idle call, and
`waitingRequests` 0 in every idle call after all three requests have appeared
in a bracket. N5 needs an idle call before the shutdown mark; it now waits
for one before it submits, so the startup order cannot decide the result.
Both changes are on `owizdom/f12-m1` (`458c563`), and both tests still fail
without the call sites.

### 10.3 Amendment 3, 2026-10-29: exact adapter rows and no free-memory floor

Approved by the approver after two measurements on the 9B model.

1. Section 3.2 computed one adapter's low-rank term over all its rows at once.
   A4 failed 4 of 4 runs: prompt 12 flipped at token 7 on a near tie (top-2
   gap 0.125). A control with base rows only matched one-at-a-time serving
   and upstream EngineV2 on all 20 prompts, so batching the base is exact and
   the drift came from the grouped float32 matmul. Each adapter row's term
   is now computed on its own `[1, L, in]` slice with the single-row
   expression, so a row's output does not depend on its batch. A4 then
   passed 20 of 20. Cost: decode with four requests on one adapter fell from
   about 34 to 26 tokens per second. N9 asserts bit equality. A cheaper
   batch-invariant layout is a follow-up, kept only if A4 still passes.
2. Section 7 set a 1 GiB free-memory floor. Both passing A2 runs had 57 MB to
   1.46 GB free with normal pressure and no swap-outs, so the floor would
   have blocked training through healthy runs; A5v2 and A3v2 never trained
   under it. The live gate now uses a floor of 0: MLX headroom, normal
   pressure and no swap-outs in the last 10 s. The floor check stays in
   `TrainingGate` for callers that set one.

### 10.4 Amendment 4, 2026-10-29: adapter loads at a forward boundary

Approved by the approver after F14 review round 2. Section 3.5 loaded a
non-resident adapter only through an idle call. Under continuous base load the
engine never goes idle: in a probe, 54 base requests finished while one
adapter request waited, and it completed only after the base load stopped. A
waiting load also held one of the four adapter slots.

1. A pending load runs on the training thread at the next forward boundary,
   after `targetForwardDidEnd`, while the engine queue waits, as a training
   piece does. At most one load runs per boundary. An idle call still loads
   when the engine is idle. A load is therefore bounded by one forward plus
   one load, and the rows of that step pause for one load.
2. An attached trainer pins its adapter (section 3.5), so `maxResident` must
   be at least `maxAdaptersPerBatch` plus one. Section 5.2's construction check
   refuses anything smaller, and the store's default `maxResident` is 5.

### 10.5 Amendment 5, 2026-10-29: the HTTP surface follows the server library

Approved by the approver after F15 review round 1, which found three places
where section 6 asked for more than `MLXLMServer` can carry. The design now
states what the node does, with no new code.

1. `logprobs` is unsupported and has no effect. The library's
   `OpenAIChatCompletionRequest` has no logprobs field, so the decoder drops
   it before the node sees it; refusing it would need a library patch.
2. `seed` is honored only at `temperature` 0, where it changes nothing.
   With `temperature` above 0 a request carrying `seed` is refused with 400,
   because `InferenceRequest` carries no seed.
3. The library's utility routes (`/tokenize`, `/detokenize`,
   `/apply-template`) answer. Every route that generates text reaches the
   node through `NodeEngine.streamChatCompletion`, so section 6's naming and
   refusal rules apply to all of them.

### 10.6 Amendment 6, 2026-10-29: a training warm-up before A2's arms

Approved by the approver after A2 at `50875a6e`. That run met four of five
verdicts at 0.2 requests per second (first token p50 1.42 s, p99 9.19 s, 1.4
optimizer updates per minute) and failed the longest-piece p99: 0.296 s
against 0.25 s. Two pieces of 14,934 exceeded 0.25 s, both in the first 30 s
of training in the process: the head piece of micro-step 2 (0.296 s, median
0.063 s) and the first optimizer update (0.619 s, median 0.008 s). No request
was in flight, memory pressure was normal and nothing was swapped out. The
first update of a fresh trainer in arm 3 took 0.088 s, so the cost is paid
once per process [INFERENCE: the first update allocates AdamW state and
compiles the update kernels].

A2 on EngineV2 therefore runs a training warm-up after its two serving
warm-up requests and before arm 0: a throwaway adapter trains through idle
calls, with no load, until one optimizer update completes, and is then
detached and removed. Its micro-steps fall outside every arm window, so they
enter no verdict. `summary.json` records them under `training_warmup`
(micro-steps, updates, seconds, longest piece and its kind). A warm-up that
reaches no update within 300 s makes the run invalid. A2 on the M0 engine is
unchanged.

### 10.7 Amendment 7, 2026-10-29: A1e trains through idle calls without the system gate

Run `2026-10-29-a1-equivalence-50875a6e` was invalid: "idle-call training
stalled after 3 micro-steps". About 28 s into the idle pass, system memory
pressure reached warning and stayed there for 300 s. Compressed memory rose
from 0.5 GB to 7.9 GB while the bench's own MLX memory held at 5.14 GB, so
other applications on the 16 GiB Mac caused it. The live gate refused every
piece, and with the GPU idle the system compressed the model's memory, so
pressure did not recover.

A1e checks that training through idle calls computes what the trainer
computes alone. The gate's policy is tested by N31 and N32. A1e's idle pass
therefore uses a gate that checks only MLX headroom, built from
`TrainingGate`'s public initializer, and its bundle's `engineConfig.gate`
records `"policy": "mlx-headroom-only"`. A2 and every other run keep
`TrainingGate.live()`.

### 10.8 Amendment 8, 2026-10-29: request timing, the A2 rate, and the engine's first-token field

Review R3 found two sentences the code does not meet, and the A2 rate in
sections 8.1 and 11.6 predates the approver's decision of 2026-10-29.

1. `enqueuedNanos` is read at node submit, before the adapter cap queue and
   any adapter load, not just before `EngineV2.submit` (section 1.4). An
   adapter request's TTFT therefore includes the wait for a batch slot and
   the load. A2's requests are base-only and never wait there, so no A2
   number changes.
2. Request events carry no `engine_first_token_offset_ns` (section 8.2),
   because `EngineScheduler.usage(of:)` is internal. A TTFT anomaly cannot
   be split into engine time and node time from the bundle. This is an M1
   follow-up, not an M1 exit condition.
3. A2 on EngineV2 runs at 0.2 requests per second, as spec 0001 now states
   for M0 and M1. The pilot at 0.5 showed this Mac serves at most about
   0.36 requests per second at A2's request size. Sections 8.1 and 11.6 read
   0.2 wherever they say 0.5.

## 11. Acceptance tests

Fixtures. Tiny: `TinySupport.makeBase()` (a 4-bit `Qwen35TextModel`),
`AdapterBank(base:)`, an `EngineScheduler` or a bare `EngineV2` built as in
section 1.1 with `kvBytes` 64 MiB, `prefillChunkSize` 16 and
`CBv2GreedySampler()`. Prompts are `TinySupport.prompt(i)` (12 tokens). Real:
the artifact in `~/.uli/models/`, A5's 20 prompts (`Real.requests`), greedy,
`maxTokens` 64, no stop tokens. Every suite keeps the tripwire: zero tests
run or any skipped test fails the run. Ids N1 to N38 name tests; they are
not milestones.

### 11.1 Patch 0003 (track T5, `node/Tests/ULINodeTests/PatchLoopObserverTests.swift`)

A recording observer logs every call, in order, with a lock.

| Id | Input | Expected |
|---|---|---|
| N1 | Bare `EngineV2` with the recorder (returns false); submit prompts 0, 1, 2 at once, `maxTokens` 8; wait for all three to finish, then 50 ms | Inside every `engineDidBecomeIdle` call, `engine.capacity()` reads `activeRequests` 0, and `waitingRequests` 0 once all three requests have appeared in a bracket (amendment 2); at least one idle call after the last finish |
| N2 | Same run | Every `targetForwardWillBegin` has non-empty, duplicate-free rows drawn from the three ids; each id appears in at least 8 and at most 9 brackets (one prefill forward, 7 decode forwards, at most one chained forward more); at least one bracket has 3 rows |
| N3 | Same run | Calls alternate strictly: each `WillBegin` is followed by its `DidEnd` before any other `WillBegin` or idle call |
| N4 | Recorder whose first idle call sleeps 200 ms and returns true; the test submits request R from another thread 50 ms into that call | The first call after that idle call returns is `targetForwardWillBegin` with R in its rows, not another idle call |
| N5 | Wait for an idle call (amendment 2), then submit one request with `maxTokens` 64; call `shutdown()` when its 4th token arrives | No idle call starts after `shutdown()` was called; `shutdown()` returns within 10 s |
| N6 | Runs N1 and N2 plus one 40-token prompt (3 prefill chunks) | `engine.untargetedForwardCount` is 0 |
| N7 | Prompts 0 to 2 at once, greedy, `maxTokens` 8, on an engine with no observer and on one with the recorder | Identical tokens for every prompt |

### 11.2 Rows, store and format (track T6)

`node/Tests/ULINodeTests/AdapterRowsTests.swift`. Adapters X and Y are
`create(seed: 1)` and `create(seed: 2)` with every `lora_b` replaced by
`MLXRandom.uniform(low: -0.01, high: 0.01)` keyed by seeds 11 and 12.
Inputs are `MLXRandom.normal` with seed 3, cast to the layer's input dtype.

| Id | Input | Expected |
|---|---|---|
| N8 | A wrapped `self_attn.q_proj` (attention layer) with `bindRows([nil, X, nil, Y])`, x `[4, 1, in]` | Rows 0 and 2 bit-identical to the unwrapped base layer on x; row 1 bit-identical to `y[1] + (10 * ((x[1] @ A_X) @ B_X)).asType(y.dtype)` computed on a `[1, 1, in]` slice; row 3 likewise for Y |
| N9 | `bindRows([X, X, nil, X])`, x `[4, 5, in]` | Row 2 bit-identical to the base; rows 0, 1, 3 within 1e-5 max absolute difference of the single-row formula |
| N10 | `bindRows([nil, nil])`, x `[2, 1, in]` | Output bit-identical to the base layer's output |
| N11 | No binding at all | Output bit-identical to the base, and `clearRows()` after any binding restores this |
| N12 | `bindRows` with 3 rows, x `[4, 1, in]` | Output bit-identical to the base for all 4 rows; `takeRowFault()` true once, then false |
| N13 | The existing `ULINodeTests` suites | All pass unchanged |

`node/Tests/ULINodeTests/AdapterStoreTests.swift`, in a temporary directory,
with `BaseIdentity(artifact: "tiny", revision: "0", weightHash: "h")`.

| Id | Input | Expected |
|---|---|---|
| N14 | `importFile` of X saved by `AdapterBank.save`, then a fresh tiny base and bank loading it through `acquire` | Arrays bitwise equal; `adapter.json` has `format` `"uli-adapter"`, `version` 1, `rank` 8, `scale` 10.0, `targets` equal to `AdapterConfig.v1Targets`, `dtype` `"float32"`, `origin` `"local"`, and `sha256` equal to the file's sha256 |
| N15 | Five corrupted copies: one byte of the safetensors flipped; `weightHash` `"other"`; sidecar `rank` 4; one NaN in an array; and id `"../x"` | `adapterFile` naming `sha256`; `adapterFile` naming `base`; `adapterFile` naming `shape`; `adapterFile` naming `finite`; `invalidAdapterID` |
| N16 | `maxResident` 2: acquire and release A, then B, then acquire C; separately pin A and B and acquire C | First case: resident set is B and C. Second case: `adapterCacheFull`, resident set still A and B |
| N17 | `maxDiskBytes` 2.5 times one adapter's bytes: import hub adapters H1, H2, use H1, import H3; then fill with local adapters L1, L2 and import L3 | H2 removed from disk, H1 and H3 kept; the last import throws `adapterStoreFull` and L1, L2 remain |
| N18 | `exportLoRAContainer(X)`, then `LoRAContainer.from(directory:)` and `load(into:)` on a second tiny base built with the same seed | `adapter_config.json` has `num_layers` equal to the layer count and `keys` equal to the targets; for prompts 0 to 5, logits of the upstream model and of uli's model with X bound by `withBound` differ by at most 1e-5 |

### 11.3 Driver and gate (track T7)

`node/Tests/ULINodeTests/EngineSchedulerTests.swift` and
`TrainingGateTests.swift`. Training uses `TrainingConfig(maxTokens: 64,
accumulation: 2, seed: 0, epochs: 1000)` and `TinySupport.examples(8)`.
Gates in driver tests are injected and allow everything unless stated.
The driver exposes an internal ordered event log (piece start and end,
forward begin and end with rows, submit, first token, finish) for tests.

| Id | Input | Expected |
|---|---|---|
| N19 | Prompts 0 to 5, base, `maxTokens` 16: one at a time, then all at once | Identical tokens per prompt across the two runs, and across a repeat of the first run |
| N20 | A run of prompt 0 with no stop tokens gives tokens t0 to t15; rerun with `stopTokens` {t3} where t3 does not occur earlier | `Completion.tokens` equals t0, t1, t2 |
| N21 | Trainer attached; an internal test hook lengthens one piece by 100 ms; the test submits R when that piece starts | In the event log, R's first forward begins after that piece ends and before any later piece starts |
| N22 | Trainer attached, no requests, until 50 idle calls ran a piece | `stats.piecesRun` equals the idle calls that ran work; each such call ran one piece |
| N23 | Trainer attached; 10 requests (prompts 0 to 9, `maxTokens` 4) at seeded random times over 2 s | No piece starts between a request's submit and its finish |
| N24 | A6 on the driver: 200 micro-steps uninterrupted, and 200 micro-steps with 50 requests (`maxTokens` 4) submitted at seeded times | Final adapter arrays within 1e-6 absolute (spec 0001, A6) |
| N25 | Trainer attached for 20 pieces | After every idle call: `model.training` false and the bank's binding `nil` |
| N26 | Trainer attached mid micro-step: `detachJobAndWait()`; then `stop()` with a new trainer attached and one request running | `detachJobAndWait` returns after at most one more piece, with no report and no update; `stop()` returns within 10 s; a later `submit` fails with `ULIError.stopped` |
| N27 | `maxConcurrentRequests` 8; adapters A to E stored; 8 requests at once, `maxTokens` 8: two each for A, B, C, then one each for D and E | Every forward has at most 4 distinct adapters; all 8 complete; E's first forward begins after the finish of some A, B, C or D request |
| N28 | Trainer on adapter T; a request naming T | Fails with `adapterNotServable(T)` |
| N29 | 4 base requests of prompt 0 submitted together; then prompt 0 again | `mtpMetricsSnapshot()` nil; `stats.packedPrefillGroups` 0; `stats.untargetedForwards` 0; the repeat's `usage.prefixCacheHitTokens` 0 |
| N30 | Internal seam forces the untargeted count to 1; then one adapter request and one base request | Adapter request fails with `adapterRowMismatch`; base request completes |
| N31 | `TrainingGate` with injected readings: active 10 GB and limit 11 GB; pressure 2; pressure 4; free 512 MiB; swap-outs 5 then 6 at t=0 and t=1, checked at t=5 and t=11.5; pressure `nil`; and pressure 1, free 4 GiB, swap-outs constant, active 6 GB, limit 12 GB | `mlxHeadroom`; `pressure`; `pressure`; `lowFree`; `swapping` then `nil`; `unreadable`; `nil` |
| N32 | Driver with a gate returning `lowFree` for 1 s, then `nil`; trainer attached | 0 pieces in the first second; `gateSkips[.lowFree]` above 0; pieces resume after |

### 11.4 Real model (track T8, `node/Tests/ULIAcceptanceTests/AcceptanceV2Tests.swift`)

| Id | Input | Expected |
|---|---|---|
| A4 | Adapter X is the A1 adapter at `$ULI_A4_ADAPTER_X`, default `runs/2026-10-28-a1-learning-2ac7bfcb.adapter.safetensors`, imported with the v1 config; a missing file fails the test. Adapter Y is `create(seed: 4)` with `lora_b` uniform in plus or minus 0.002 keyed by seed 5. Node phase: the 20 prompts submitted at once, even indices naming X and odd naming Y, plus 10 base requests of prompts 0 to 9 interleaved, `topLogprobs` 2. Record tokens, then shut down, drop every reference and clear MLX's cache. Reference phase: load a fresh base, `exportLoRAContainer` then `LoRAContainer.load` for X, run each X prompt alone on an `EngineV2` with `maxConcurrentRequests` 1; then the same for Y on another fresh base | Before the reference phase, MLX active memory is under 1 GB. For every one of the 20 prompts, the first 64 tokens are identical. At least 10 forwards held 2 or more distinct adapters (`stats.maxDistinctAdaptersInForward` at least 2 and the event log count). X and Y each change at least one prompt's tokens against base. On a mismatch the test reports the first differing position and both top-2 logprob gaps |
| A5v2 | A5's procedure on `EngineScheduler`: the 20 prompts one at a time with no trainer, then with a trainer attached after 2 micro-steps | First 64 tokens identical for every prompt |
| A5b | Prompts 0 to 7 submitted at once, twice: all base, then odd indices naming Y | Prompts 0, 2, 4, 6: first 64 tokens identical across the two runs |
| A3v2 | A3's test on `EngineScheduler` | Peak added at most 1.0 GB; active added under adapter plus optimizer state plus 64 MB |

### 11.5 HTTP (track T9, `node/Tests/ULINodeHTTPTests/NodeHTTPTests.swift`)

In-process router over a tiny base; base id `tiny`; adapter X stored.

| Id | Input | Expected |
|---|---|---|
| N33 | `POST /v1/chat/completions`, `model` `tiny`, one user message, `max_tokens` 8 | 200; one choice; `usage.completion_tokens` at most 8 |
| N34 | Same with `model` `tiny:x` | 200; content equals the text `EngineScheduler.stream` yields for the same templated prompt with adapter X |
| N35 | `model` `tiny:nope`; `model` `other`; `model` `tiny:A/../b` | 404; 404; 400 |
| N36 | `stream` true | SSE `data:` chunks ending with `data: [DONE]` |
| N37 | A request with `tools`; a request naming an adapter attached to a trainer | 400; 409 |
| N38 | `uli-node` options parsed with no `--host` | Host `127.0.0.1` |

### 11.6 Measurement exit (wave 12)

| Test | Pass |
|---|---|
| A1 | Spec 0001 A1 threshold on EngineV2: adapter at least base plus 15 points |
| A1e | All 200 losses bit-identical, and every adapter array bit-identical after the last micro-step. With A1, this stands in for an overnight retrain: training through idle calls computes what the trainer computes alone, and the trainer that computes it produced the graded adapter. If M1 changes `Trainer`, A1 must be retrained instead |
| A2 | Spec 0001 A2 thresholds at 0.5 requests per second; bundle valid; `untargetedForwardCount` 0 |
| A3 | Spec 0001 A3 thresholds |

## 12. Pre-mortem

It is M1's close and the approver does not accept it. Why, ranked:

| Rank | Reason | Countermeasure in this design |
|---|---|---|
| 1 | A2's update rate fails at 0.5 requests per second: the GPU is rarely idle [INFERENCE: at about 2.7 s per request, an infinite-server queue is empty for exp(-0.5 x 2.7), about 26% of the time, which fits about one 4-micro-step update per minute] | One piece per idle call with an immediate re-step, so no idle time goes to polling; the pilot before the full run; idle fraction and pieces per arm in every bundle; open question 1 |
| 2 | A4 tokens differ from the reference by float order, not by a bug | The per-adapter term is M0's and upstream's formula; the reference runs on EngineV2 too, one request at a time; scales match the activation dtype; the test reports logprob gaps at the first divergence |
| 3 | A forward path bypasses the bracket and serves an adapter request with base weights | `untargetedForwardCount` with fail-closed handling (3.6); MTP, packed prefill and the prefix cache are off by construction; N6, N29, N30 |
| 4 | Training on the engine queue stalls shutdown or trips the watchdog | Pieces were at most 0.83 s under memory pressure against a 30 s step timeout and a 10 s drain bound; the patch never calls the observer while draining; N5, N26 |
| 5 | The gate starves training on a normal Mac, because macOS free memory excludes file cache | Skip counts by reason in every bundle; thresholds are parameters; open question 6 |
| 6 | `MLXLMServer` does not build against uli's pins | Its build is F15's first step; the fallback is a direct Hummingbird router |
| 7 | EngineV2 base tokens differ from M0's loop, which confuses A5 | A5 on EngineV2 compares EngineV2 with EngineV2 only |
| 8 | A review finds the driver resembles d-inference's bridge | The driver is written from `BenchCBv2Core` and the public `EngineV2` API only; review R3 checks spec 0001 section 4.7 |
| 9 | Base plus KV plus adapters plus training swaps on 16 GiB | The 8.4 GB budget, the fixed KV budget, the gate, and `A3v2` |
| 10 | A piece overflows a dispatch thread's stack | Pieces run on uli's 16 MiB training thread (2.4) |

## 13. Alternatives not taken

| Alternative | Why not |
|---|---|
| Paged KV backend | Needs segment sizes and probed dtypes for Qwen3.5, and its benefit is prefix sharing, which is off (1.2) |
| Training on uli's own thread while the engine runs | Both would build graphs on one global stream at once; the engine's own comment requires external evaluation to go through its queue (`EngineLoopV2.onEngineQueueSync`) |
| Using `onEngineQueueSync` to run training | Internal, and it cannot tell uli when the engine is idle |
| Many pieces per idle call with an arrival flag set in `submit` | Needs a second patch site in `EngineV2.submit`; one piece per call plus FIFO ordering gives the same bound with none |
| Inferring rows from a wrapped `CBv2SteppableModel` | Forward arguments name no request |
| A task-local adapter per request | The engine queue runs no Swift tasks for forwards, so task-local values do not reach the layers |
| Splitting each step into one sub-batch per adapter | Needs scheduler changes and multiplies forwards per step |
| A fused multi-adapter kernel | Spec 0001 later goal L4; the per-adapter grouping is what section 4.4 specifies |
| Prefix cache on with salts in M1 | No M1 test needs it, and recurrent prefix reuse adds checkpoint risk |
| A direct Hummingbird server from the start | `MLXLMServer` already implements the OpenAI surface and SSE |
| Measuring the mlx pin gap | The fix is unreachable on this Mac and with a precompiled metallib (8.3) |

## 14. Open questions for the approver

1. A2 at 0.5 requests per second may leave too little idle GPU for one update
   per minute (pre-mortem rank 1). Decided 2026-10-29: run the 2-arm pilot first, and if
   it fails the update rate, decide between the rate, the threshold, or a
   lever such as `accumulation` 2.
2. M1 uses the contiguous backend. Should a later run repeat A2 on the paged
   backend, given that the fleet's backend cannot be checked without reading
   d-inference?
3. A1 on EngineV2. Decided 2026-10-29: grade the saved round-2 adapter and
   run the 200-micro-step equivalence check A1e; no overnight retrain.
4. Disk eviction removes only hub-origin adapters, so in M1 it never fires
   outside tests. Acceptable until M2?
5. Delete the M0 `Scheduler` after M1 closes, or keep it as the comparison
   loop?
6. Is 1 GiB free memory the right training floor, given that both passing
   A2 runs had 3.6 GiB or more? Decided 2026-10-29: start at 1 GiB and
   revisit after the pilot.
7. A4 uses the A1 adapter file under `runs/`, which git ignores. Copy it to
   `~/.uli/fixtures/` and record its sha256 in the A4 evidence?

## Related

- [Spec 0001](../specs/0001-uli-v1.md)
- [Design 0001: node M0 seams](0001-node-m0-seams.md)
- [Design 0002: measurement runs and evidence bundles](0002-measurement-and-evidence.md)
- [Design 0003: layer-granular stepping](0003-layer-granular-stepping.md)
- [M0 close](../reports/2026-10-28-m0-close.md)
- [Tasks](../TASKS.md)
