# Design 0003: layer-granular stepping

> Last updated: 2026-10-28

Status: Implemented (`4357476`), 2026-10-27. Work started on the approver's "keep building" after the proposal; no separate written approval. Real-model effect: [A3 and A2 report](../reports/2026-10-27-layered-a3-a2.md).

How a training micro-step is split into one piece per decoder layer, so a
waiting request runs after at most one piece instead of a whole micro-step. This
is the fix spec 0001 section 4.2 planned for an A2 failure, and the
[A3 report](../reports/2026-10-27-a3-memory.md) triggered it: one 65-token
example takes 2.5 to 7.8 s as a single micro-step.

## Mechanism

A micro-step becomes a resumable state machine with 2L + 2 pieces for L decoder
layers (L = 32 for Qwen3.5-9B):

1. Embed: `h0 = embed(tokens)`, evaluated and stored.
2. Forward piece i, for i = 0 to L - 1: `h(i+1) = layer_i(h(i))` with the
   adapter bound and the model in training mode, evaluated; only `h(i+1)` is
   kept, not the layer's internal activations.
3. Head: logits and masked loss from `h(L)`, and the cotangent of `h(L)` by a
   vector-Jacobian product through the final norm and output head. The head
   holds no adapter.
4. Backward piece i, for i = L - 1 down to 0: recompute layer i from the stored
   `h(i)` inside a vector-Jacobian product with respect to `h(i)` and that
   layer's adapter arrays, given the cotangent of `h(i+1)`; evaluate; add the
   adapter gradients to the accumulator; keep the cotangent of `h(i)`.
5. After backward piece 0, the micro-step ends exactly as in design 0001
   (accumulation, AdamW, report).

Between any two pieces the scheduler may run serving steps. The trainer keeps
its stored hidden states, cotangent and piece index across them; serving never
reads or writes them.

## Interface

| Change | Where |
|---|---|
| `Trainer.advance(shouldYield: () -> Bool) throws -> MicroStepReport?` runs pieces until a micro-step ends (returns its report) or `shouldYield()` is true between pieces (returns `nil`). `microStep()` becomes `advance { false }` | `node/Sources/ULINode/Trainer.swift`, design 0001 contract |
| The scheduler's training unit becomes one `advance` call whose `shouldYield` returns true when a request is waiting | `node/Sources/ULINode/Scheduler.swift` |
| `MicroStepReport` gains `pieces` and `longestPieceNanos` | `node/Sources/ULINode/Contract.swift` |
| Patch `0002`: public per-layer entry points on the Qwen3.5 text model: embed, layer count, run layer i on a full sequence with no cache (building that layer's attention or gated-delta mask as the full forward does), and final norm plus head | `patches/mlx-swift-lm/0002-*.patch` |

The EngineV2 idle hook planned as patch `0002` for M1 becomes patch `0003`.

Patch `0002` adds this protocol to `MLXLLM` and conforms `Qwen35TextModel` and
`Qwen35Model` (the latter forwards to its language model):

```swift
/// Runs a language model one decoder layer at a time over a full sequence
/// with no KV cache. Composing the four calls equals `callAsFunction(_:cache:)`
/// with `cache: nil`.
public protocol LayerwiseLanguageModel {
    var layerwiseCount: Int { get }
    func layerwiseEmbed(_ inputs: MLXArray) -> MLXArray
    func layerwiseLayer(_ index: Int, _ hidden: MLXArray) -> MLXArray
    func layerwiseHead(_ hidden: MLXArray) -> MLXArray
}
```

`layerwiseLayer` builds the masks the full forward builds for that layer kind
with a `nil` cache, and passes `nConfirmed: 0` and no checkpoint. `layerwiseHead`
applies the final norm, then `lm_head`, or the tied embedding when there is no
`lm_head`.

## Invariants

1. A request waiting when a piece ends runs before the next piece.
2. Gradients equal those of the whole-sequence micro-step, within float
   tolerance, because each backward piece recomputes exactly its layer.
3. Only stored hidden states (L + 1 arrays of tokens by hidden size) and one
   layer's activations are live at once, so the peak no longer grows with depth.
4. Determinism (design 0001, invariant 6) holds: serving between pieces does
   not touch trainer state.

## Expected effect and limits

| Quantity | Expectation |
|---|---|
| Worst-case added wait at 65 tokens | about 50 to 100 ms, one piece [INFERENCE: profile in `docs/JOURNAL.md`, a 2.6 to 4.3 s micro-step over 66 pieces] |
| Peak memory added by training | lower than the 1.19 GB measured, since one layer's activations are live [INFERENCE] |
| Total micro-step time | slightly higher, each layer is computed twice |
| Long examples | a backward piece grows faster than linearly with tokens (32 to 49 s per 256-token micro-step); v1 keeps `maxTokens` at 256 and A2's examples short |

## Tests

| Test | Checks |
|---|---|
| Piecewise gradients equal whole-step gradients on the tiny model | invariant 2 |
| A request submitted mid micro-step starts after at most one piece | invariant 1 |
| Interleaved serving between pieces leaves the adapter bit-identical | invariant 4 |
| Patch `0002` per-layer forward composes to the full forward | patch correctness |

## Amendments

### 2026-10-27, from track T3

1. `advance` runs at least one piece before it may yield, so a `shouldYield`
   that always returns true still makes progress.
2. `shouldYield` is asked after every piece except the last one of a
   micro-step; the end of a micro-step is not a yield point.
3. While a micro-step is suspended, the adapter arrays and the trainer's
   counters are unchanged (the update happens only when the micro-step ends,
   as in design 0001), and the model is in eval mode.
4. The micro-step's report counts every piece across all `advance` calls, and
   `longestPieceNanos` is the longest single piece.

### 2026-10-27, from track I5

5. `Trainer.discardSuspended()` and `Trainer.isSuspended` are public. Detaching
   a job discards its suspended micro-step: no gradient, no update, no report.
6. The scheduler's `shouldYield` is also true when a stop is requested or the
   job is detached, so `stop` and `detachJobAndWait` wait for at most one piece.
7. Gradients of a micro-step join the accumulator only when it ends, so a
   discarded micro-step leaves no trace.

### 2026-10-27, from review R2 and the A2 run

8. The end-of-step update (accumulation, AdamW, `bank.replace`) becomes the
   last piece, with a yield point before it, so a micro-step has 2L + 3 pieces
   and `longestPieceNanos` covers every unit a request can wait behind.
9. `MicroStepReport.longestPieceKind` names the kind of the longest piece:
   `embed`, `forward`, `head`, `backward` or `update`.
10. Detaching, or attaching a different trainer, while a micro-step is
    suspended discards it on the loop thread before the next unit, so
    amendment 5 holds when no piece is in flight.

### 2026-10-28, from the M0 go or no-go report

11. The head piece computes the final norm, output head and loss only at the
    positions whose next token is a completion token. RMS norm and the output
    head act on each position independently, so the loss and the gradient
    with respect to the last hidden state are those of the full head.
12. The node caps MLX's buffer cache at 1 GiB by default (`Memory.cacheLimit`),
    set when the scheduler starts; a caller can pass another value or none.
    The [cache-cap report](../reports/2026-10-28-a2-cache-cap.md) measured the
    effect.

### 2026-10-28, from the A2 run after the head fix

The [A2 report after the head fix](../reports/2026-10-28-a2-head-fix.md)
found backward pieces longest in 67 of 77 micro-steps, median 0.23 s, maximum
0.67 s. With a median that close to A2's 0.25 s bound, no tail fix alone can
pass A2; each piece has to get smaller.

13. Sublayer pieces. Every Qwen3.5 decoder layer is two residual blocks: the
    mixer block, `h = x + mixer(input_layernorm(x))`, where the mixer is
    gated-delta or full attention, and the MLP block,
    `y = h + mlp(post_attention_layernorm(h))`. Patch 0002 gains
    `layerwiseSublayer(_ index: Int, _ part: Int, _ hidden: MLXArray)`, with
    part 0 the mixer block and part 1 the MLP block, and the two composed
    equal `layerwiseLayer`. Forward and backward pieces run one sublayer each,
    so a micro-step has 4L + 3 pieces (131 for 32 layers). The backward piece
    for a sublayer recomputes only that sublayer, so the extra activation
    memory is one hidden state per layer.
    [INFERENCE: from the config, the MLP holds about 151 M weights per layer
    (3 x 4096 x 12288) against about 70 to 100 M in the mixer projections, so
    the MLP backward piece should take a little over half of today's piece.]
14. Piece timing. `MicroStepReport` gains `pieceNanos`, the compute time of
    every piece in order. `a2-serving` writes one `piece` event per piece in
    candidate arms, with its index, kind, layer, part and duration. Where the
    longest pieces fall (one layer kind, one sublayer, or anywhere) separates a
    compute floor from spikes caused by memory or the system.
15. Invariants stay as they are: loss and every gradient equal the whole-layer
    reference within the tolerance already used for amendment 11, and A5 and
    A6 still pass.

## Follow-on, not part of this design

A gated-delta backward Metal kernel. The pinned kernel has no gradient, so
training takes the step-by-step ops path, and the profile suggests the backward
pass dominates. A fused backward kernel would cut micro-step time; it is a
separate design if M0's numbers make it worth building.

## Related

- [Spec 0001, sections 4.2 and 8](../specs/0001-uli-v1.md)
- [Design 0001: node M0 seams](0001-node-m0-seams.md)
- [Trainer](../architecture/trainer.md)
- [Scheduler](../architecture/scheduler.md)
