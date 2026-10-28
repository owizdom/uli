# Design 0003: layer-granular stepping

> Last updated: 2026-10-28

Status: Implemented (`4357476`), 2026-10-27. Work started on the approver's "keep building" after the proposal; no separate written approval. Real-model effect: [A3 and A2 report](../reports/2026-10-27-layered-a3-a2.md). Amendments 16 to 22 (time-chunked gated-delta backward): Approved by the approver, 2026-10-28, then parked the same day: the [quiet-machine A2 run](../reports/2026-10-28-a2-quiet-machine.md) passes the piece bound without it, and its added compute would endanger the update rate; library default `recurrenceChunk` 0, bench default 32, `ULIError.invalidConfig` added.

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

### 2026-10-28, from the A2 report with sublayer pieces (row 8c)

Approved 2026-10-28, parked the same day, not implemented. The
[A2 report with sublayer pieces](../reports/2026-10-28-a2-sublayer-pieces.md)
found the gated-delta mixer's backward piece the largest compute tail: p50
0.081 s, p99 0.381 s, 36 of the 60 pieces over 0.25 s. That one piece
recomputes the projections, convolution and recurrence, then runs the whole
recurrence backward on the ops path. Amendments 16 to 22 split it by time.
Forward pieces, attention layers, MLP pieces, the head and the update do not
change.

Inputs read from that report's evidence bundle (`events.jsonl.gz`, `piece`
and `micro_step_end` events). They are not in the frozen report, so they are
marked as inference until a report records them.

| Input | Value [INFERENCE: computed from the bundle] |
|---|---|
| Sequence length | 61 to 104 tokens, median 66; the recurrence runs over T = tokens minus 1, so T is 60 to 103 |
| Gated-delta mixer backward, per micro-step median | about 8.8 ms plus 1.06 ms per step of T (least squares, 61 micro-steps, layers other than 0 and 30) |
| Gated-delta mixer forward, same fit | about 9.4 ms plus 0.35 ms per step of T |
| Backward tail by layer | layer 30, the first gated-delta backward of each micro-step: p50 0.103 s, p90 0.426 s, 18 of the 36 pieces over 0.25 s. The other 23 layers: p50 0.081 s, p90 0.110 s, p99 0.260 s, 18 of 1,403 over |
| Repeated short pieces | forward gated-delta mixer, layers other than 0: p50 0.032 s, max 0.215 s, 0 of 1,403 over 0.25 s. MLP backward of gated-delta layers: p50 0.029 s, 6 of 1,464 over |
| Longest piece per micro-step with every gated-delta mixer backward left out | p50 0.184 s, p90 0.359 s, p99 0.829 s |

The last row bounds what this amendment can do. Even a free gated-delta
backward leaves A2 failing in that run's memory state; the spikes of the
report's findings 4 and 5 need the clean-memory run (`docs/TASKS.md`, row
8f). Amendments 16 to 22 are necessary for A2 and not sufficient.

16. Mixer stages. Patch 0002 gains a second protocol in `MLXLLM`, conformed
    by `Qwen35TextModel` and forwarded by `Qwen35Model`:

    ```swift
    /// The gated-delta mixer of a decoder layer as three stages, for training
    /// (design 0003, amendment 16). For gated-delta layer i, hidden x of shape
    /// [1, T, hidden] and consecutive ranges r_0 ..< r_(n-1) covering 0 ..< T,
    /// in training mode:
    ///   s = layerwiseMixerInputs(i, x)                       // [q, k, v, a, b, z]
    ///   state = nil; for r in ranges:
    ///     [y_r, state] = layerwiseMixerRecurrence(i, s[0 ..< 5] sliced to r on axis 1, state: state)
    ///   x + layerwiseMixerOutput(i, concatenated(y_r, axis: 1), gate: s[5])
    /// equals layerwiseSublayer(i, 0, x).
    public protocol LayerwiseRecurrentMixer {
        /// Whether part 0 of layer `index` is a gated-delta mixer.
        func layerwiseIsRecurrent(_ index: Int) -> Bool
        /// inputLayerNorm, the four input projections, the causal convolution
        /// from a zero state, SiLU, and q and k normalisation: [q, k, v, a, b, z].
        func layerwiseMixerInputs(_ index: Int, _ hidden: MLXArray) -> [MLXArray]
        /// The recurrence over the steps of [q, k, v, a, b] from `state` (nil is
        /// the zero state), always on the ops path: [y, newState].
        func layerwiseMixerRecurrence(_ index: Int, _ inputs: [MLXArray], state: MLXArray?) -> [MLXArray]
        /// The gated output norm and `out_proj`, without the residual.
        func layerwiseMixerOutput(_ index: Int, _ y: MLXArray, gate: MLXArray) -> MLXArray
    }
    ```

    The stages call the helpers `Qwen35GatedDeltaNet.callAsFunction` already
    uses (`projectInputs`, `decodeConv`, the conv activation, `normalizedQK`,
    `gatedOutputNorm`, `outProj`), on the path that a `nil` cache,
    `nConfirmed: 0` and no checkpoint take. They add no branch to the serving
    forward. `layerwiseMixerRecurrence` calls `gatedDeltaUpdate` with the
    layer's `aLog`, `dtBias` and `useBlockedSeq`, and `useKernel: false`
    whatever the training flag, because the Metal kernel has no gradient.
    The gates `g` and `beta` are elementwise in time, so computing them per
    range equals computing them over the sequence. At Qwen3.5-9B (config
    `linear_num_key_heads` 16, `linear_num_value_heads` 32,
    `linear_key_head_dim` and `linear_value_head_dim` 128) the shapes are: q
    and k [1, T, 16, 128]; v, z and y [1, T, 32, 128]; a and b [1, T, 32];
    state [1, 32, 128, 128] in float32. The patch is MIT code written against
    the pinned `mlx-swift-lm` and copies nothing from d-inference. MLX itself
    needs no change: `vjp` already differentiates the ops path through the
    `CustomFunction` chunks in `GatedDelta.swift` (`gatedDeltaOps`).

17. Backward plan of a gated-delta mixer. When `recurrenceChunk` is above 0
    and the model conforms to `LayerwiseRecurrentMixer`, the backward piece of
    part 0 of a gated-delta layer becomes 1 + n pieces, for the n time ranges
    of amendment 18. Call the block input `x`, the cotangent of the block
    output `dh`, and the state entering range j `S_j`.
    1. Out piece. Recompute `s = layerwiseMixerInputs(i, x)` and the
       recurrence range by range, outside any VJP, keeping each `S_j` and `y`.
       Then take the VJP of `layerwiseMixerOutput` with respect to `y`, `z`
       and the layer's `out_proj` adapter arrays, given `dh`. Keep `dy` and
       `dz`; add the adapter gradients to the step.
    2. Recurrence piece j, for j = n - 1 down to 0. Take the VJP of
       `layerwiseMixerRecurrence` on range j with respect to q, k, v, a, b and
       `S_j`, given `dy` on range j and `dS_(j+1)`. `dS_n` is a float32 zero
       array, since the final state feeds nothing. Keep the five input
       cotangents of range j and `dS_j`; free `S_j`. Range 0 starts from the
       `nil` state, as the unsplit forward does, so its VJP takes no state.
    3. Recurrence piece 0 also runs the input stage: the VJP of
       `layerwiseMixerInputs` with respect to `x`, given the input cotangents
       concatenated over the ranges and `dz`. The cotangent of `x` is `dh`
       plus that result, since the block is `x + mixer(inputLayerNorm(x))`.
       The piece then frees every staged array of the layer.

    The out piece repeats the forward piece's work and adds a small VJP. Each
    recurrence piece runs a forward, a recompute and a backward over at most
    `recurrenceChunk + 15` steps, as the unsplit piece does over all T.

18. Time ranges and configuration. `TrainingConfig.recurrenceChunk: Int`,
    default 0, is the last initializer parameter. 0 keeps amendment 13's one
    backward piece per sublayer. Any other value is a positive multiple of
    16, `gatedDeltaRecomputeChunk` in `GatedDelta.swift`, so every range
    starts on a boundary of the ops path's own recompute chunks. The split
    recurrence then runs the same chunks on the same inputs as the unsplit
    one. `Trainer.init` throws `ULIError.invalidConfig` for any other value.
    `Trainer.recurrenceRanges(steps:chunk:)` returns the ranges: n is
    ceil(T / chunk), less 1 when n > 1 and the last range would hold fewer
    than 16 steps. Range j is `j * chunk ..< (j + 1) * chunk`, and the last
    range ends at T, so no range holds more than `chunk + 15` steps.
    `uli-bench` gains `--recurrence-chunk N`, default 32, passed to the
    `TrainingConfig` of all three runs. The library default stays 0 until an
    A2 run supports changing it.

    Why 32: the out piece costs about 9.4 + 0.35 T ms, and a recurrence piece
    of k steps about 9 + 0.71 k ms, the backward fit less one forward
    [INFERENCE: from the fits above]. The two balance near k = T / 2, 32
    steps at the median T of 65. A smaller chunk adds 24 pieces per extra
    range without lowering the longest floor, which the out piece sets. A
    larger one makes recurrence pieces the longest: chunk 64 allows ranges
    of 79 steps, about 0.065 s.

19. Stored state and memory. The staged arrays of one layer live from its
    out piece to its recurrence piece 0, then are freed, so the peak still
    does not grow with depth (invariant 3). Activations are bfloat16 (config
    `dtype`) and states float32 [INFERENCE: activation dtype follows the
    quantized model's scales].

    | Array | Shape at Qwen3.5-9B | Bytes | Kept from, until |
    |---|---|---|---|
    | q, k, v, a, b, z | amendment 16 | 24,704 per token | out piece, recurrence piece 0 |
    | `dy`, `dz` | [1, T, 32, 128] each | 16,384 per token | out piece, recurrence piece 0 |
    | Input cotangents of the ranges done | as q, k, v, a, b | up to 16,512 per token | recurrence piece j, piece 0 |
    | `S_j` for j = 1 to n - 1, and `dS` | [1, 32, 128, 128] float32 | 2,097,152 each, n in all | out piece, recurrence piece j |
    | Residual cotangent `dh` | [1, T, 4096] | 8,192 per token | as today |

    Peak extra at chunk 32: about 7.9 MB at T = 65 (n = 2), 12.2 MB at T =
    103 (n = 3), 31.5 MB at T = 255, the `maxTokens` cap (n = 8). The stored
    hidden states take 65 x 8,192 bytes per token, 34.6 MB at T = 65.

20. Labels. `PieceInfo` moves to `Contract.swift` and gains
    `stage: String?`, `"out"` or `"recurrence"`, and `chunk: Int?`, the
    range index of a recurrence piece. Both default to nil, which an unsplit
    piece keeps. `Trainer.plan(layers:sublayers:recurrent:steps:chunk:)`
    lists a micro-step's pieces in order. With chunk 0, or no recurrent
    layer, it equals `pieceInfos(pieces: 2 * L * S + 3, sublayers: S)`; with
    steps under 1 it is `[update]`. `MicroStepReport.pieceLabels:
    [PieceInfo]`, default empty, carries the micro-step's plan, parallel to
    `pieceNanos`. The piece count now depends on T, so `a2-serving` labels
    pieces from `pieceLabels` and keeps `pieceInfos` only as a fallback for
    an empty list. Its `piece` events gain `stage` (0 none, 1 out, 2
    recurrence) and `chunk` (-1 none). `longestPieceKind` keeps its five
    kinds.

    A micro-step has 4L + 3 + R n pieces for R gated-delta layers. At
    Qwen3.5-9B, L = 32 and R = 24 (`full_attention_interval` 4). At chunk 32
    that is 155 pieces for T up to 47, 179 for T 48 to 79, and 203 for T 80
    to 111, so A2's sequences give 179 or 203. The tiny test model has
    19 + 3n.

21. Invariants.
    1. Visibility. The new pieces write only the suspended step. Adapter
       arrays, the accumulator, optimizer state and counters change only in
       the update piece (amendments 3, 7 and 8). `discardSuspended` drops the
       staged arrays with the step.
    2. Ownership. Each adapter key belongs to exactly one backward piece. The
       out piece of gated-delta layer i owns
       `layers.i.linear_attn.out_proj.lora_a` and `.lora_b`. Recurrence pieces
       own no key, since the recurrence holds no linear layer. With
       `recurrenceChunk` above 0, `Trainer.init` throws
       `ULIError.invalidConfig` when a `linear_attn.` key other than
       `out_proj` exists, so the input stage owns no key either. Spec 0001
       section 4.3 never targets those projections. The precondition in
       `beginOrResume` checks this partition over the plan.
    3. Serving between pieces. Every staged array is evaluated before its
       piece returns and lives only in the step. Serving runs the kernel path
       with its own cache and never reads it. Serving between any two pieces
       leaves gradients and adapter bit-identical to an uninterrupted
       micro-step (design 0001, invariant 6).
    4. Gradients. Forward pieces are unchanged, so the loss is bit-identical
       to `recurrenceChunk` 0. Every gradient equals both the unsplit and the
       whole-sequence reference within amendment 15's tolerance.
    5. Bound. No piece runs the recurrence VJP over more than
       `recurrenceChunk + 15` steps. The out piece runs the recurrence forward
       over T, the same work as that layer's forward piece.
    6. Release. After recurrence piece 0 of a layer, the step holds no staged
       array of any layer.

22. More pieces and the longest piece. The report's finding 2 read the rise
    in the longest piece, with 131 pieces, as more draws from the same heavy
    tails. The bundle shows where those tails sit. Outside the gated-delta
    backward, 24 pieces went over 0.25 s. Sixteen run once per micro-step:
    head 10, update 4, embed 1 and layer 0's forward 1. The other 8 are
    repeated pieces that read layer weights: 6 MLP backward, 1 MLP forward
    and 1 attention backward. The forward gated-delta mixer, p50 0.032 s, had
    0 of 1,403 outside layer 0. The new pieces are short, about 0.035 s each
    at T = 65. Recurrence pieces read no base weight; every array they read,
    the previous piece wrote. Only recurrence piece 0 reads weights, the input
    projections that the out piece of the same layer read moments earlier.
    Across repeated kinds the p99 is about 2 to 3 times the p50, so the
    compute tail scales with work, and halving the work should halve it
    [INFERENCE]. Two risks remain. A fixed stall would not shrink, and A2
    would show it on an out or recurrence piece of layer 30. If short pieces
    spike at the MLP backward's rate of 6 in 1,464 whatever they read, 48
    more pieces add about 0.2 spikes per micro-step [INFERENCE]. The A2 events
    with `stage` and `chunk` tell the two apart, and a larger
    `--recurrence-chunk` cuts the count without a rebuild. The plan folds the
    input stage into recurrence piece 0 and short remainders into the
    previous range. It adds 48 pieces at the median length, against 64 for
    amendment 13.

Expected effect at chunk 32, all [INFERENCE: from the fits above]:

| Quantity | Report | Expected |
|---|---|---|
| Gated-delta mixer backward at T = 65, p50 | 0.078 s, one piece | out about 0.035 s; recurrence about 0.032 s, and 0.040 s for piece 0 |
| Same, p99 | 0.381 s | about 0.10 to 0.13 s if the tail scales with work; layer 30 unchanged if it is a fixed stall |
| Pieces per micro-step | 131 | 179 or 203 |
| Compute per micro-step | 5.25 s, p50 | about 0.4 to 0.7 s more: n pieces of about 9 ms overhead in each of 24 layers |
| Extra peak memory | none | 8 to 12 MB at T = 65 to 103, one layer at a time |

Alternatives not taken:

| Alternative | Why not now |
|---|---|
| A backward Metal kernel | The pin has none. A hand-written delta-rule backward kernel inside a `CustomFunction` is a far larger job, and it matches the ops path only within tolerance. It stays the follow-on below |
| Stage arrays and range states stored by the forward piece | Saves the out piece's recompute, but keeps 24 layers resident, about 90 to 160 MB at T = 65 to 103, on a machine already short of memory (report finding 5) |
| The Metal kernel for the out piece's forward recurrence | Faster, but its states differ in bits from the ops path, so recurrence pieces would differentiate around a slightly different trajectory |
| A separate input-stage piece | 24 more pieces per micro-step for a few milliseconds of work each |
| Chunk 16 | The out piece already sets the floor; each extra range adds 24 pieces |

Pre-mortem: A2 still fails after F11, why?

| Failure | Mitigation in this design |
|---|---|
| Gradients differ from the unsplit sublayer: a missing residual `dh`, a wrong `dS_n` seed, or ranges out of order | Tests G1 and G2 compare every gradient with the unsplit and whole-sequence references; T values cover 1, 2 and 3 ranges and a merged remainder |
| The stages drift from the real mixer forward | The stages reuse the forward's own helpers; test P1 compares them with `layerwiseSublayer` on every gated-delta layer of the tiny model |
| More pieces raise the longest piece again (finding 2) | Recurrence pieces are short and read no base weight (amendment 22); the plan adds 48 pieces, not 64; A2 events carry `stage` and `chunk`, so the claim is checked per piece; a larger `--recurrence-chunk` cuts the count |
| The tail is a fixed stall under memory pressure, not compute | The split cannot fix that; the bundle shows A2 failing even without the gated-delta backward. Row 8f runs A2 with other applications closed, which separates the two |
| Compute per micro-step rises and the update rate falls further | About 0.4 to 0.7 s per micro-step; the A2 run reports compute per micro-step; `--recurrence-chunk` trades pieces for size without a rebuild |
| Staged arrays outlive their layer and add memory pressure | Invariant 6 and test V4 check that the step holds none after recurrence piece 0 |
| `a2-serving` mislabels pieces, since the count no longer determines them | `pieceLabels` carries the plan; test L4 checks it against `Trainer.plan` |
| A bad chunk is accepted and silently breaks alignment | `Trainer.init` throws; test R2 |
| An input-projection adapter loses its gradient | `Trainer.init` throws; test R3 |

Tests for track T4, all on the tiny model unless stated (layers 0 to 2
gated-delta, layer 3 attention). Ranges use chunk 16, so tiny sequences
reach several ranges. Every existing test passes unchanged at the default
`recurrenceChunk` 0. The gradient tolerance is the one in `AdvanceTests.swift`:
`allClose(rtol: 1e-3, atol: 1e-3 * scale + 1e-8)`, with scale the
reference's largest absolute value.

| ID | Test | Setup | Expect |
|---|---|---|---|
| R1 | `amendment18_recurrenceRanges` | `Trainer.recurrenceRanges(steps:chunk:)` on (1, 16), (10, 16), (16, 16), (17, 16), (31, 16), (32, 16), (40, 16), (48, 16), (60, 32), (65, 32), (79, 32), (80, 32), (103, 32) | `[0..<1]`; `[0..<10]`; `[0..<16]`; `[0..<17]`; `[0..<31]`; `[0..<16, 16..<32]`; `[0..<16, 16..<40]`; `[0..<16, 16..<32, 32..<48]`; `[0..<32, 32..<60]`; `[0..<32, 32..<65]`; `[0..<32, 32..<79]`; `[0..<32, 32..<64, 64..<80]`; `[0..<32, 32..<64, 64..<103]` |
| R2 | `amendment18_invalidChunkThrows` | `Trainer.init` with `recurrenceChunk` -16, 8, 24, 33, then 0, 16, 32, 48 | The first four throw `ULIError.invalidConfig`; the last four do not |
| R3 | `amendment21_inputProjectionTargetThrows` | Adapter targets `AdapterConfig.v1Targets` plus `linear_attn.in_proj_z`; chunk 16, then chunk 0 | Chunk 16 throws `ULIError.invalidConfig`; chunk 0 does not |
| L1 | `amendment20_planTinyFortySteps` | `Trainer.plan(layers: 4, sublayers: 2, recurrent: [true, true, true, false], steps: 40, chunk: 16)` | 25 entries: 0 embed; 1 to 8 forward (0,0) to (3,1); 9 head; 10 backward (3,1); 11 backward (3,0), no stage; then for i = 2, 1, 0: backward (i,1); (i,0) `out`; (i,0) `recurrence` chunk 1; (i,0) `recurrence` chunk 0; 24 update |
| L2 | `amendment20_planChunkZeroEqualsAmendment13` | Same plan with chunk 0; again with chunk 16 and `recurrent` all false | Both equal `Trainer.pieceInfos(pieces: 19, sublayers: 2)` |
| L3 | `amendment20_planCountsQwen35_9B` | `layers: 32, sublayers: 2`, `recurrent` true where i % 4 != 3, chunk 32, steps 47, 48, 65, 79, 80, 103 | Counts 155, 179, 179, 179, 203, 203 |
| L4 | `amendment20_reportCarriesPlan` | Chunk 16, one example of 41 tokens (T = 40), accumulation 1 | `pieces` 25; `pieceLabels` equals L1's plan; `pieceNanos.count` 25. An example of 1 token gives `pieceLabels == [update]` |
| P1 | `amendment16_stagesComposeToMixerBlock` | Training mode; layers 0, 1, 2; x the input of part 0 of that layer for `Tiny.prompt`, T in 1, 16, 40, 47; ranges from R1 at chunk 16 | `x + layerwiseMixerOutput(...)` against `layerwiseSublayer(i, 0, x)`: largest absolute difference at most 1e-5 (exact equality expected; the message prints it) |
| P2 | `amendment16_isRecurrentMatchesLayerKinds` | Tiny model and the `Qwen35Model` wrapper | `[true, true, true, false]` for both |
| P3 | `amendment16_rangesComposeToOneCall` | Layer 0 inputs at T = 40; ranges `[0..<16, 16..<40]` against one call over `0..<40` | `y` and the final state each within 1e-5 |
| P4 | `amendment16_recurrenceDifferentiableInEvalMode` | Eval mode, T = 20; VJP of `sum(y)` with respect to q | Finite, not all zero, within 1e-5 of the same VJP in training mode |
| G1 | `amendment21_gradientsMatchUnsplit` | Two trainers on one base, adapter from `AdvanceTests.makeAdapter` with seed 13, one example; chunk 16 against 0; T in 10, 17, 40, 48 | Loss bit-identical; same key set; every key within the tolerance; every reference gradient non-zero; the six `linear_attn.out_proj` keys present |
| G2 | `amendment21_gradientsMatchWholeSequence` | As the raw-gradient test in `AdvanceTests.swift`, chunk 16, T = 40 | Every key within the tolerance of the whole-sequence `valueAndGrad` |
| O1 | `amendment21_everyKeyOwnedOnce` | Internal `Trainer.ownedKeys(_:piece:)` over L1's plan and the tiny adapter's keys | Each key in exactly one piece; the out piece of layer i owns exactly its two `out_proj` keys; recurrence, forward, embed, head and update pieces own none |
| V1 | `amendment21_suspendedStepChangesNothing` | Chunk 16, T = 40, accumulation 1, `shouldYield` always true | After every `advance` that returns nil: adapter arrays bit-identical to before the micro-step, `microSteps` and `optimizerUpdates` unchanged, model in eval mode. The call that returns a report applies exactly one update |
| V2 | `amendment21_servingBetweenPiecesIsBitIdentical` | As the determinism test in `AdvanceTests.swift`, chunk 16, T = 40, accumulation 2, two micro-steps, a greedy generation between every two pieces | Final adapter arrays and `lastStepGradients` bit-identical to the uninterrupted trainer |
| V3 | `amendment21_discardDuringRecurrence` | Chunk 16, T = 40; yield after piece 13 (the out piece of layer 2), `discardSuspended`, then run a micro-step to the end | `stagedArrayCount` 0 after the discard; `lastStepGradients` bit-identical to a fresh trainer's first micro-step on the same example |
| V4 | `amendment21_stagedArraysReleased` | Chunk 16, T = 40, one piece per `advance` | Internal `stagedArrayCount` above 0 after an out piece and after a recurrence piece with chunk above 0; 0 after every other piece |

Seam for track F11. Declarations only; bodies are F11's.

| Declaration | File |
|---|---|
| `TrainingConfig.recurrenceChunk: Int`, default 0, last initializer parameter | `node/Sources/ULINode/Contract.swift` |
| `ULIError.invalidConfig(String)` | `node/Sources/ULINode/Contract.swift` |
| `PieceInfo`, moved, with `stage: String?` and `chunk: Int?`, both defaulting to nil in `init` | `node/Sources/ULINode/Contract.swift` |
| `MicroStepReport.pieceLabels: [PieceInfo]`, default empty, last initializer parameter | `node/Sources/ULINode/Contract.swift` |
| `public static func recurrenceRanges(steps: Int, chunk: Int) -> [Range<Int>]` | `Trainer` |
| `public static func plan(layers: Int, sublayers: Int, recurrent: [Bool], steps: Int, chunk: Int) -> [PieceInfo]` | `Trainer` |
| `internal static func ownedKeys(_ keys: [String], piece: PieceInfo) -> [String]` and `internal var stagedArrayCount: Int`, test-visible only | `Trainer` |
| `LayerwiseRecurrentMixer` (amendment 16) | `patches/mlx-swift-lm/0002-layerwise-language-model.patch` |
| `--recurrence-chunk N`, default 32 | `node/Sources/uli-bench/Support.swift` |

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
