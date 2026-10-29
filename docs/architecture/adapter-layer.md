# Adapter layer and bank

> Last updated: 2026-10-29

How the node puts any number of LoRA adapters on one resident base model
without copying it, and how one adapter, or none, is chosen per forward pass.
For people changing `node/Sources/ULINode/`.

## Context

The node serves the base model and trains adapters on the same weights (spec
0001, section 4.3). Upstream `QLoRALinear` holds one adapter pair as module
parameters, so a second adapter means a second wrap, and its parameters change
the model's key set. uli needs many adapters, a per-forward choice, and a base
model whose parameter keys never change.

## Mechanism

```mermaid
flowchart TB
  Bank[AdapterBank: entries per adapter id] -->|setActive, withBound, replace| Binding[AdapterBinding: bound arrays and scale, or nil]
  Binding --> Q[AdapterQuantizedLinear]
  Binding --> L[AdapterLinear]
  Q -->|super.callAsFunction| Base[shared base arrays]
  L -->|super.callAsFunction| Base
```

1. `AdapterBank.init` walks `loraLayers` and, for each target key a decoder
   layer has, replaces that `QuantizedLinear` with an `AdapterQuantizedLinear`
   (or a `Linear` with an `AdapterLinear`) through `update(modules:)`. The new
   layer is built from the old one's arrays, so no weight is copied, and its
   path is `layers.<index>.<target>`.
2. Every wrapped layer holds the bank's single `AdapterBinding`. On each call it
   returns the base output, plus `scale * ((x @ a) @ b)` cast to the base dtype
   when the binding holds a pair for its path (`addLowRank`).
3. The bank stores each adapter's arrays in its own entries, keyed by path plus
   `.lora_a` or `.lora_b`. `setActive` points the binding at an adapter's
   arrays, or at nothing. `withBound` binds arrays for the length of one closure
   and then restores the previous binding. A gradient closure uses it, so the
   traced arrays flow through the forward pass. `replace` stores the arrays an
   optimizer step produced.
4. `create` draws `lora_a` uniformly in plus or minus 1/sqrt(input dims) from the
   seed and sets `lora_b` to zero, so a new adapter's output equals the base.
5. For EngineV2 forwards, `bindRows` gives each row its own adapter, or none. It
   resolves each distinct adapter once and records the adapter group of every
   row (`AdapterBinding.Rows.rowGroup`). A wrapped layer then walks the rows in
   order. An adapter row gets its low-rank term on its own `[1, L, in]` slice,
   the single-row formula, added to that row of the base output. A base row is
   copied from the base output untouched. The slices are joined in row order.
   Per-row terms make an adapter row's rounding independent of how many rows
   share the adapter, which A4 needs to match a one-request reference exactly.
   The cost is one small matmul pair per adapter row per layer. When every row
   is base the layer returns the base output. `clearRows` removes the row
   binding, and a row binding takes precedence over the single one.
6. `AdapterStore` keeps adapters on disk, each in a directory with a sidecar, and
   holds at most `maxResident` of them in the bank. `acquire` loads and pins an
   adapter, `release` unpins it, and the least recently released unpinned adapter
   leaves memory first. The file format is in
   [the adapter format reference](../reference/adapter-format.md).

## Invariants

1. Base parameter keys never change: the adapter layers subclass the layers
   they replace and register no low-rank parameters (`AdapterQuantizedLinear`,
   `AdapterLinear`).
2. No binding means exactly the base output (`addLowRank` returns its input).
3. A model takes one bank only; a second throws `ULIError.alreadyInstalled`
   (`AdapterBank.init`).
4. The four fused gated-delta input projections are never wrapped, because
   `AdapterConfig.v1Targets` does not name them.
5. The binding and the bank's bookkeeping are lock-protected, so `active` reads
   are safe from any thread (`AdapterBinding`, `AdapterBank.active`).
6. `replace` accepts only the adapter's existing keys and shapes.
7. A row binding fails closed: if a wrapped layer sees a batch whose size differs
   from the bound row count, it returns the base output for every row and raises a
   fault that `takeRowFault` reports once (`addLowRank`, `AdapterBinding.takeFault`).
8. A base row's output is bit-identical to the base layer's output on that row, in
   any mix (`addLowRank`).
9. A pinned adapter is never evicted from memory, and a `"local"` adapter is never
   evicted from disk (`AdapterStore.acquire`, `AdapterStore.makeRoom`).
10. An adapter file loads only if its sidecar, hash, base identity, shapes and values
   check (`AdapterStore.acquire`).
11. `create`, `load` and `save` evaluate MLX arrays on the caller's thread, so
   call them only while no scheduler loop is running a unit for this model.
   Spec 0001 section 4.2 gives the GPU to one loop, and the bank does not
   enforce this rule.

## Failure modes

| Failure | Behavior |
|---|---|
| Unknown adapter id in `setActive`, `parameters(of:)`, `remove`, `arrays(of:)`, `replace` | Throws `ULIError.unknownAdapter` |
| Unknown adapter id in `withBound` | Binds the given arrays with the default scale; the method cannot throw for it |
| `load` of a file whose keys or shapes do not match the installed sites | Throws |
| `bindRows` names an adapter the bank lacks | Throws `ULIError.unknownAdapter`; the previous row binding stays |
| Batch size differs from the bound row count | Base output for all rows; `takeRowFault` is true once |
| Store load of a corrupt or foreign file | Throws `ULIError.adapterFile` naming the check |
| `acquire` with every resident adapter pinned | Throws `ULIError.adapterCacheFull` |
| Import that cannot fit under `maxDiskBytes` after evicting hub adapters | Throws `ULIError.adapterStoreFull` |
| `create`, `load` or `save` while a scheduler loop runs a unit for the model | Two threads evaluate on the GPU at once; the bank does not detect it |

## Code map

| Concern | File and symbol |
|---|---|
| The binding the layers read | `node/Sources/ULINode/AdapterLayer.swift` (`AdapterBinding`) |
| The adapter layers and the low-rank term | `node/Sources/ULINode/AdapterLayer.swift` (`AdapterQuantizedLinear`, `AdapterLinear`, `addLowRank`) |
| Install, create, activate, save, load | `node/Sources/ULINode/AdapterBank.swift` (`AdapterBank`) |
| The trainer's seam | `node/Sources/ULINode/AdapterBank.swift` (`arrays(of:)`, `withBound`, `replace`) |
| Per-row binding | `node/Sources/ULINode/AdapterBank.swift` (`bindRows`, `clearRows`, `takeRowFault`) and `AdapterLayer.swift` (`AdapterBinding.Rows`, `addLowRank`) |
| Store, LRU, sidecar, export | `node/Sources/ULINode/AdapterStore.swift` (`AdapterStore`) |
| Loading the base model | `node/Sources/ULINode/BaseModel.swift` (`BaseModel.load`) |

## Related

- [Adapter file format](../reference/adapter-format.md)
- [Design 0004: M1 adapter serving](../design/0004-m1-adapter-serving-on-enginev2.md)
- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
- [Spec 0001](../specs/0001-uli-v1.md)
- [Glossary](../glossary.md)
