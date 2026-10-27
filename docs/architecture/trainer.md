# Trainer

> Last updated: 2026-10-27

How the node trains one adapter one micro-step at a time, on the frozen base
model it also serves, so a scheduler can stop between any two micro-steps. For
people changing `node/Sources/ULINode/Trainer.swift`.

## Context

The pinned `LoRATrain.train` runs a whole training loop and has no
single-step entry (wave 0 report, Q4), and its adapter is a set of module
parameters. uli's adapters live in the bank as plain arrays (design 0001,
amendment 1), and the scheduler must be able to run a serving step between any
two training steps. So uli has its own step.

## Mechanism

```mermaid
flowchart TB
  Pick[next example from the epoch order] --> Mode[model.train true]
  Mode --> Grad[valueAndGrad over the adapter arrays]
  Grad -->|inside the closure| Bound[bank.withBound: traced arrays bound]
  Bound --> Fwd[forward, masked cross entropy]
  Grad --> Acc[add gradients to the accumulator]
  Acc -->|every accumulation steps, or the last step| Opt[AdamW per array, bank.replace]
  Acc --> Eval[evaluate everything produced]
  Opt --> Eval
  Eval --> Back[model.train false, report]
```

1. `init` tokenizes each example as the prompt followed by the completion,
   encoded separately so the boundary is exact, and truncates to `maxTokens`.
2. The order of examples is a Fisher-Yates shuffle driven by a SplitMix64
   generator seeded from `seed` and the epoch number. It never touches MLX's
   global random state.
3. `microStep` switches the model to training mode, which routes the Qwen3.5
   gated-delta layers to their differentiable path (patch `0001`). It takes
   `valueAndGrad` over the adapter's arrays in sorted key order. Inside the
   closure, `withBound` binds the traced arrays, so the forward pass reads them.
4. The loss is float32 next-token cross entropy over completion tokens only,
   averaged over those tokens.
5. Gradients add up across micro-steps. Every `accumulation` micro-steps the
   mean gradient goes through AdamW, one array at a time with `applySingle` and
   a per-array state, and the results go to `AdapterBank.replace`. The job's
   last micro-step flushes a partial accumulation instead of dropping it.
6. Loss, gradients, accumulators, optimizer state and new arrays are evaluated
   before the method returns. Eval mode is restored by `defer`, including on
   error.

## Invariants

1. Only the adapter's arrays receive gradients; the base model's arrays are
   never written (`microStep` differentiates the adapter arrays only).
2. `microStep` returns only after everything it produced is evaluated, so no
   lazy work spills into the next serving step.
3. The model is in eval mode whenever `microStep` is not running.
4. The binding is restored after every micro-step (`withBound`), so serving
   never sees a traced array.
5. Same seed, examples and order give the same adapter, with or without serving
   steps in between, because the trainer keeps all its state itself.
6. `isFinished`, `microSteps` and `optimizerUpdates` are lock-protected.

## Failure modes

| Failure | Behavior |
|---|---|
| The adapter is not in the bank | `init` throws `ULIError.unknownAdapter` |
| Every epoch consumed | `microStep` throws `ULIError.jobFinished` |
| A completion fully truncated away, or a sequence under 2 tokens | Loss 0 and zero gradient for that micro-step |

## Defaults

| Setting | Value | Source |
|---|---|---|
| Tokens per micro-step | 256 | `TrainingConfig.maxTokens` |
| Micro-steps per update | 4 | `TrainingConfig.accumulation` |
| Learning rate | 1e-4 | `TrainingConfig.learningRate` |
| Weight decay | 0.01 | `AdamW` default in the pinned `mlx-swift` |

## Code map

| Concern | Symbol in `node/Sources/ULINode/Trainer.swift` |
|---|---|
| Tokenization and data order | `Trainer.init` |
| One step | `Trainer.microStep` |
| Progress counters | `Trainer.isFinished`, `Trainer.microSteps`, `Trainer.optimizerUpdates` |

## Related

- [Scheduler](scheduler.md)
- [Adapter layer and bank](adapter-layer.md)
- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
