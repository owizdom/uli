# M2 scout S5: trainer state a checkpoint must hold, 2026-10-29

> Last updated: 2026-10-29

Read-only scout (`claude-haiku-5-5`) at `4884bc9`, written to file by the
orchestrator. The orchestrator re-read `AdamState` and the trainer's update
loop. [I] marks an inference. Frozen record.

## 1. State

| State | Where | Save and restore | Citation |
|---|---|---|---|
| Micro-steps `stepsDone`, updates `updatesDone` | `Trainer`, private | Getters only, no setter | `node/Sources/ULINode/Trainer.swift:42-43`, `:90-91` |
| Accumulation count `pending`, partial sums `accumulated` | private | Both reset at an optimizer update, so a checkpoint at an update boundary holds none | `Trainer.swift:47-48`, `:402-411` |
| AdamW moments and step per key, `optimizerState` | private `[String: AdamState]` | Readable through `innerState()`; `AdamState`'s stored values and initialisers are internal, so a restore cannot be built through the public API | `Trainer.swift:46`, `:388-397`; `vendor/mlx-swift/Source/MLXOptimizers/Optimizers.swift:187-208` |
| Optimizer hyperparameters | `AdamW`, weight decay default 0.01 | Configuration, not state; the learning rate is set before each update | `Trainer.swift:39`, `:60`, `:387`; `Optimizers.swift:416-422` |
| In-flight micro-step | private `Step` | Not saved; a suspended step is discarded and rerun | `Trainer.swift:96-138`, `:192-196` |
| Epoch, data cursor, shuffle | Derived | Pure function of `stepsDone`, seed and example count | `Trainer.swift:219-224`, `:432-452` |
| Learning-rate schedule | Derived | Pure function of `stepsDone` and config | `Trainer.swift:69-87` |
| Adapter arrays | `AdapterBank` | Public `save` and `load` as safetensors | `node/Sources/ULINode/AdapterBank.swift:118-150` |

## 2. Notes

1. The trainer calls `applySingle` itself and keeps its own state map; it
   never uses the optimizer's internal storage (`Trainer.swift:392-397`).
2. `mlx-swift` resolves as a remote SwiftPM package
   (`node/Package.swift:21`); `scripts/bootstrap.sh:42-45` patches only
   `mlx-swift-lm`. A change to `AdamState` would need a new patch path.
3. No training-time randomness: random arrays use explicit keys in
   `AdapterBank.create` only, and the adapter layers have no dropout
   (`AdapterBank.swift:77-84`; `node/Sources/ULINode/AdapterLayer.swift:111-145`).
4. At accumulation 4, 100 micro-steps end on an update boundary [I].
5. A bit-identical check is stricter than spec 0001's A7, which asks for a
   resume and A1 accuracy. A bit-identical run is on record: the A1e bundle
   in `evidence/2026-10-29-a1-equivalence-v2/` (correction by the
   orchestrator; the scout missed it).

## Not found

1. Any checkpoint or resume code, or `Codable` on the trainer, config or optimizer state.
2. A public initialiser or setter for `AdamState`.
3. A test that resumes a trainer in a new process.
