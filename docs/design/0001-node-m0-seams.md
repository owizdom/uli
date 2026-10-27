# Design 0001: node M0 seams

> Last updated: 2026-10-27

Status: In progress, 2026-10-27.

The public types and signatures of the M0 node library, `ULINode`, that the M0
tests target and the implementers fill in. The behavior they must have is set by
[spec 0001](../specs/0001-uli-v1.md) sections 4.2 and 4.3 and tests A1, A2, A3,
A5 and A6. Stub bodies throw `ULIError.unimplemented` until wave 3 replaces them.

## Package

| Item | Value |
|---|---|
| Package | `node/Package.swift`, swift-tools-version 6.2, macOS 14 |
| Dependencies | `../vendor/mlx-swift-lm` by local path (built by `scripts/bootstrap.sh`); Layr-Labs `mlx-swift` at `eedca444` for `MLX`, `MLXNN`, `MLXOptimizers` |
| Library | `ULINode` |
| Executable | `uli-bench`: measurement runs for A1, A2 and A3 on the real model |
| Test targets | `ULINodeTests`: fast, on a tiny random Qwen3.5 built from a `Qwen35TextConfiguration`. `ULIAcceptanceTests`: the real artifact in `~/.uli/models/` |
| Runtime file | `vendor/mlx.metallib`, copied next to every binary and test bundle that links MLX |

## Types

| Type | Role | Key members |
|---|---|---|
| `ULIError` | Every thrown error | `unimplemented(String)`, `unknownAdapter(AdapterID)`, `notInstalled`, `jobFinished` |
| `AdapterID` | Names one adapter | `init(_ raw: String)` |
| `AdapterConfig` | Shape of one adapter | `rank` (8), `scale` (10.0), `targets` (`AdapterConfig.v1Targets`) |
| `BaseModel` | The resident base model and tokenizer | `static func load(directory:) async throws`, `init(model:tokenizer:)` |
| `AdapterBank` | Installs uli's adapter layer once and holds any number of adapters | `init(base:targets:)`, `create(_:config:seed:)`, `remove(_:)`, `setActive(_:)`, `active`, `parameters(of:)`, `save(_:to:)`, `load(_:from:config:)` |
| `TrainingExample` | One prompt and its target completion | `prompt`, `completion` |
| `TrainingConfig` | One job's hyperparameters | `maxTokens` (256), `accumulation` (4), `learningRate` (1e-4), `seed` (0), `epochs` (1) |
| `Trainer` | Runs one micro-step at a time for one adapter | `microStep() throws -> MicroStepReport`, `isFinished`, `microSteps`, `optimizerUpdates` |
| `MicroStepReport` | What one micro-step did | `loss`, `tokens`, `optimizerUpdated`, `durationNanos` |
| `InferenceRequest` | One greedy generation request | `id`, `promptTokens`, `maxTokens`, `adapter`, `stopTokens` |
| `Completion` | Its result and timing | `tokens`, `enqueuedNanos`, `firstTokenNanos`, `finishedNanos` |
| `Scheduler` | The one loop that owns the GPU | `init(base:bank:)`, `start()`, `stop() async`, `submit(_:) -> CompletionHandle`, `attach(_:)`, `detachJob()`, `microStepReports` |
| `CompletionHandle` | Awaits one request | `value() async throws -> Completion` |

## Invariants the tests rely on

1. `AdapterBank.init` replaces each target linear exactly once and keeps a
   reference to the base weight arrays; it allocates no copy of them.
2. With no active adapter, a wrapped layer returns exactly its base output.
3. `setActive` takes effect on the next forward pass and on no earlier one.
4. `Trainer.microStep` puts the model in training mode, runs forward and
   backward over at most `maxTokens` tokens, applies an optimizer update every
   `accumulation` micro-steps, evaluates every array it produced, restores eval
   mode, and only then returns.
5. Only the active adapter's arrays receive gradients; base arrays never change.
6. Given the same seed, examples and order, the adapter after N micro-steps is
   the same whether or not serving steps ran between them.
7. `Scheduler` runs serving and training on one thread, one unit at a time. A
   waiting request always runs before the next micro-step.

## Amendments

### 2026-10-27, from track T1's contract gaps

1. Adapter arrays belong to `AdapterBank`, not to the base model's module tree.
   The key set of `model.parameters()` is the same before `AdapterBank.init`,
   after it, and after any `create`. Training differentiates with respect to the
   active adapter's arrays directly.
2. `create` leaves `active` unchanged. Removing the active adapter sets `active`
   to `nil`. A second `AdapterBank` on a model that already has one throws
   `ULIError.alreadyInstalled`.
3. `Scheduler.microStepReports`, `Trainer.isFinished`, `Trainer.microSteps`,
   `Trainer.optimizerUpdates` and `AdapterBank.active` are safe to read from any
   thread while the scheduler runs.
4. Generation ends when it produces a token in `stopTokens`; that token is not
   included in `Completion.tokens`.
5. `MicroStepReport` gains `startNanos` and `endNanos` (`DispatchTime` uptime),
   used for invariant 7 and for A2's added-wait measurement.
6. The adapter file format is defined at M1 in a `reference/` page; M0 tests
   only round-trip it through `save` and `load`.

### 2026-10-27, files and the internal seam for wave 3

Each reference type has its own file so implementation tracks never share one.

| File | Track | Holds |
|---|---|---|
| `node/Sources/ULINode/Contract.swift` | contract owner | Shared value types and `ULIError` |
| `node/Sources/ULINode/BaseModel.swift` | I2 | `BaseModel` |
| `node/Sources/ULINode/AdapterBank.swift` | I2 | `AdapterBank` and the internal seam below |
| `node/Sources/ULINode/AdapterLayer.swift` | I2 | uli's adapter layer |
| `node/Sources/ULINode/Trainer.swift` | I3 | `Trainer` |
| `node/Sources/ULINode/Scheduler.swift` | I1 | `Scheduler`, `CompletionHandle`, greedy generation |

The adapter layer subclasses `QuantizedLinear` (and `Linear` for unquantized
targets), sharing the base arrays as `QLoRALinear` does, so the base parameter
keys keep their names (amendment 1). Its low-rank arrays are not module
parameters; the bank owns them and binds the active pair per forward.

Internal API that I2 provides and I3 and I1 use, all `internal`:

| Member | Contract |
|---|---|
| `AdapterBank.arrays(of:) throws -> [String: MLXArray]` | The adapter's arrays keyed by layer path plus `.lora_a` or `.lora_b` |
| `AdapterBank.withBound(_ id: AdapterID, arrays: [String: MLXArray], _ body: () throws -> T) rethrows -> T` | Runs `body` with `arrays` bound as the active adapter in every wrapped layer, then restores the previous binding. Used inside a gradient closure so the traced arrays flow through the forward pass |
| `AdapterBank.replace(_ id: AdapterID, arrays: [String: MLXArray]) throws` | Stores updated arrays after an optimizer step; same keys and shapes only |

## Related

- [Spec 0001](../specs/0001-uli-v1.md)
- [Wave 0 scout answers](../reports/2026-10-27-wave0-scout-answers.md)
