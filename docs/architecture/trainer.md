# Trainer

> Last updated: 2026-10-29

How the node trains one adapter one micro-step at a time, on the frozen base
model it also serves, split into pieces so a scheduler can run a serving step
after any piece. For people changing `node/Sources/ULINode/Trainer.swift`.

## Context

The pinned `LoRATrain.train` runs a whole training loop and has no
single-step entry (wave 0 report, Q4), and its adapter is a set of module
parameters. uli's adapters live in the bank as plain arrays (design 0001,
amendment 1), and the scheduler must be able to run a serving step between any
two training steps. So uli has its own step.

## Mechanism

```mermaid
flowchart TB
  Pick[next example from the epoch order] --> Embed[piece 0: embed]
  Embed --> Fwd[pieces 1 to LS: forward sublayer part q of layer i, keep only its output]
  Fwd --> Head[piece LS+1: loss and cotangent of the last hidden state]
  Head --> Bwd[pieces LS+2 to 2LS+1: backward sublayer, last to first]
  Bwd -->|vjp over the sublayer input and its adapter arrays| Add[add sublayer gradients to the step]
  Add --> End[piece 2LS+2, the update: accumulate, AdamW, bank.replace]
  End --> Rep[report]
  Fwd -.->|shouldYield true| Susp[suspended, returns nil]
  Head -.-> Susp
  Bwd -.-> Susp
  Add -.->|yield point before the update| Susp
  Susp -.->|next advance call| Fwd
```

1. `init` tokenizes each example as the prompt followed by the completion,
   encoded separately so the boundary is exact, and truncates to `maxTokens`.
2. The order of examples is a Fisher-Yates shuffle driven by a SplitMix64
   generator seeded from `seed` and the epoch number. It never touches MLX's
   global random state.
3. `Trainer.advance` runs a micro-step as a state machine of 2·L·S + 3 pieces for
   L decoder layers of S sublayers each (design 0003, amendment 13). Qwen3.5 has S = 2:
   part 0 is the mixer half `x + mixer(inputLayerNorm(x))`, part 1 is the MLP half
   `h + mlp(postAttentionLayerNorm(h))` (`layerwiseSublayer`, patch `0002`); composing the
   two equals `layerwiseLayer` bit for bit in eval, so a 32-layer model has 131 pieces. The base model must conform to
   `LayerwiseLanguageModel` (patch `0002`), or `advance` throws.
   The piece at index 0 embeds the tokens. Pieces 1 to L·S run one sublayer each, layer 0 part 0 first, and
   keep only that sublayer's output hidden state. The head piece selects, from the last hidden
   state, the rows of the positions whose next token is a completion token
   (position p predicts token p + 1, so p from `completionStart - 1` to the
   second to last). Only those rows go through the final norm, the output head
   and the cross entropy, in one `valueAndGrad` over the last hidden state
   (design 0003, amendment 11). The cotangent has the full shape and is zero
   at the unselected positions. With no completion token left, the head piece
   skips the head: loss 0 and a zero cotangent. The
   next L·S pieces run from the last sublayer to the first: each recomputes that sublayer
   from its stored input inside an MLX `vjp` with respect to that input and
   its adapter arrays (part 0 owns the keys of `layers.<i>.` outside `mlp.`, part 1 owns
   `layers.<i>.mlp.`; every key belongs to exactly one sublayer), given the
   cotangent of its output. The adapter gradients join the step's gradients and
   the stored input is released. The last piece, index 2·L·S + 2, is the update
   described in item 7. Each piece's time is recorded in `MicroStepReport.pieceNanos`, in piece
   order, with the same `max(elapsed, 1)` as `computeNanos` (design 0003, amendment 14). Its maximum is
   `longestPieceNanos`; `Trainer.pieceInfo(of:layers:sublayers:)` names the layer and part of an index. A sequence under 2 tokens has no loss and runs the
   update alone, one piece.
4. Inside a piece, `withBound` binds the adapter arrays, and the piece sets
   training mode, which routes the Qwen3.5 gated-delta layers to their
   differentiable path (patch `0001`). A `defer` restores eval mode at the end
   of every piece, so the model is in eval mode between pieces.
5. The loss is float32 next-token cross entropy over completion tokens only,
   averaged over those tokens. The head never sees the prompt positions, which
   keeps the logits at completion length times the vocabulary instead of
   sequence length times the vocabulary.
6. Yield points: `advance` runs at least one piece per call, then asks
   `shouldYield` after each piece except the last of the micro-step, so the
   update piece has a yield point before it. A true
   answer returns nil and leaves the micro-step suspended in the trainer
   (`Trainer.Step`: stored hidden states, cotangent, piece index, gradients so
   far). The next call resumes at the next piece. `Trainer.microStep` is
   `advance { false }`.
7. Only the last piece, the update (`Trainer.update`), changes anything
   visible. The step's gradients add to
   the accumulator, and every `accumulation` micro-steps the mean gradient goes
   through AdamW, one array at a time with `applySingle` and a per-array state,
   and the results go to `AdapterBank.replace`. The job's last micro-step
   flushes a partial accumulation instead of dropping it. The counters move
   there too, and the step's raw gradients are kept in `lastStepGradients`,
   which only tests read.
8. Every piece evaluates what it produced before it ends, and the update piece
   evaluates the accumulators, optimizer state and new arrays. The report
   (`MicroStepReport`) counts the pieces across all calls and carries
   `longestPieceNanos` and `longestPieceKind` (`embed`, `forward`, `head`,
   `backward` or `update`) for the longest single piece, the update included.
   `computeNanos` is the time spent inside pieces, so it excludes time suspended
   between `advance` calls. `startNanos` and `endNanos` span the whole
   micro-step, suspended time included, so `durationNanos - computeNanos` is the
   time spent suspended.
9. `Trainer.discardSuspended` drops a suspended micro-step: no update, no
   counter change, no report. The next `advance` starts that example again.
10. The learning rate of an update comes from `Trainer.learningRate(base:step:totalSteps:decayStart:)`.
    `step` is the 1-based count of micro-steps done, including the one whose update this is.
    `totalSteps` is the number of examples times `epochs`, and `decayStart` is the number of
    examples times the epochs before the last `decayEpochs`. Up to `decayStart`, or when
    `decayStart` is not below `totalSteps`, the rate is `learningRate`. After it the rate is
    `learningRate * (totalSteps - step + 1) / (totalSteps - decayStart)`: the first decayed
    step still uses `learningRate`, each later one is lower by the same amount, and the last
    uses `learningRate / (totalSteps - decayStart)`, never 0. `decayEpochs` 0 keeps the rate
    constant, and a `decayEpochs` above `epochs` decays over the whole job. The update
    piece sets the AdamW optimizer's `learningRate` to that value before its `applySingle`
    calls, which read it when they build their graph. Micro-steps that apply an update
    report the rate in `MicroStepReport.learningRate`; the others report nil.

## Checkpoint and restore

`Trainer.checkpoint(job:)` returns a `TrainerCheckpoint`: the adapter arrays, the AdamW
first moment, second moment and step of every key, the counters, the example count and the
training config. It throws `ULIError.checkpoint` naming the boundary while a partial update is
pending, because the accumulated gradients are not part of a checkpoint. A suspended
micro-step does not change the result. `TrainerCheckpoint.write(to:)` and `read(from:)` use one
safetensors file: arrays under `adapter/`, `m/`, `v/` and `step/` plus the key, and metadata for
the format, version, counters, config and job.

`Trainer.restore(_:)` runs before the first micro-step. It checks, in order, that no
micro-step has run, the example count, the config, and the key set and shapes of the adapter
and moments. Each failure throws `ULIError.checkpoint` naming the check and leaves the trainer
unchanged. It then builds each key's state with `AdamW.newState`, overwrites its three arrays in
place with `MLXArray._updateInternal`, replaces the bank's arrays and sets the counters, so
every later update still runs mlx's own `applySingle`. The data order, the learning rate and
the epoch follow from the counters, the seed and the config, so a resumed job continues
bit for bit.

## Invariants

1. Only the adapter's arrays receive gradients; the base model's arrays are
   never written (`advance` differentiates the adapter arrays only).
2. The loss and the cotangent of the last hidden state equal those of the head
   over all positions with the completion mask, because RMS norm and the output
   head act on each position independently. A test builds that reference from
   the public layerwise API and compares the loss and every raw gradient,
   including a one-token completion and a fully truncated one
   (`HeadPositionsTests`).
3. Gradients equal those of one whole-sequence `valueAndGrad`, within float
   tolerance, because each backward piece recomputes exactly its layer. A test
   compares the raw gradients in `lastStepGradients` with the whole-sequence
   ones; on the tiny model they agree exactly.
4. Each piece returns only after everything it produced is evaluated, so no
   lazy work spills into a serving step.
5. The model is in eval mode whenever no piece is running, including while a
   micro-step is suspended.
6. The binding is restored after every piece (`withBound`), so serving never
   sees a traced array.
7. While a micro-step is suspended, the adapter arrays and the counters are
   unchanged.
8. Same seed, examples and order give the same adapter, with or without serving
   steps between pieces, because the trainer keeps all its state itself.
9. `isFinished`, `microSteps`, `optimizerUpdates` and `isSuspended` are
   lock-protected.
10. The update is one piece with a yield point before it, so `longestPieceNanos`
    covers every unit a request can wait behind.
11. The micro-steps before `decayStart` run at `learningRate` whatever `decayEpochs` is, so a
    decayed job and a constant-rate job with the same seed and examples hold the same adapter
    after those steps (`LearningRateDecayTests`). `MicroStepReport.learningRate` is non-nil
    exactly when `optimizerUpdated` is true, and it equals `Trainer.learningRate` at that
    micro-step.

12. A checkpoint exists only at an update boundary, and restoring one changes no arithmetic of
    the update: resumed and uninterrupted training agree bit for bit (`CheckpointTests`).

## Failure modes

| Failure | Behavior |
|---|---|
| The adapter is not in the bank | `init` throws `ULIError.unknownAdapter` |
| Every epoch consumed | `advance` and `microStep` throw `ULIError.jobFinished` |
| The base model has no per-layer entry points | `advance` throws `ULIError.invalidConfig` |
| A piece throws | The suspended micro-step is dropped and the error propagates |
| A completion fully truncated away | Loss 0 and zero gradient for that micro-step |
| A sequence under 2 tokens | One piece, the update, with loss 0 and zero gradient |
| `checkpoint` between micro-steps of one update | `ULIError.checkpoint` naming the boundary |
| `restore` on a started trainer, or a checkpoint that differs in examples, config or shapes | `ULIError.checkpoint` naming the check; the trainer is unchanged |

## Defaults

| Setting | Value | Source |
|---|---|---|
| Tokens per micro-step | 256 | `TrainingConfig.maxTokens` |
| Micro-steps per update | 4 | `TrainingConfig.accumulation` |
| Learning rate | 1e-4 | `TrainingConfig.learningRate` |
| Decay epochs | 0, a constant rate | `TrainingConfig.decayEpochs` |
| Weight decay | 0.01 | `AdamW` default in the pinned `mlx-swift` |

## Code map

| Concern | Symbol in `node/Sources/ULINode/Trainer.swift` |
|---|---|
| Tokenization and data order | `Trainer.init` |
| Head rows and loss | `Trainer.runPiece` (head branch), `Trainer.lastHeadRows` for tests |
| One step, resumable | `Trainer.advance`, `Trainer.Step` |
| Fixed-length wrapper | `Trainer.microStep` |
| The update piece | `Trainer.update` |
| Learning-rate schedule | `Trainer.learningRate(base:step:totalSteps:decayStart:)`, `Trainer.decayStart` |
| Piece labels | `Trainer.pieceInfo(of:layers:sublayers:total:)`, `Trainer.pieceInfos(pieces:sublayers:)` |
| Report fields | `MicroStepReport.computeNanos`, `MicroStepReport.longestPieceKind`, `MicroStepReport.learningRate`, `Trainer.makeReport` |
| Raw gradients for tests | `Trainer.lastStepGradients` |
| Dropping a suspended step | `Trainer.discardSuspended` |
| Checkpoint and restore | `Trainer.checkpoint(job:)`, `Trainer.restore(_:)`, `Trainer.isAtUpdateBoundary`, `TrainerCheckpoint` in `node/Sources/ULINode/Checkpoint.swift` |
| Progress counters | `Trainer.isFinished`, `Trainer.microSteps`, `Trainer.optimizerUpdates` |

## Related

- [Scheduler](scheduler.md)
- [Design 0003: layer-granular stepping](../design/0003-layer-granular-stepping.md)
- [Adapter layer and bank](adapter-layer.md)
- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
