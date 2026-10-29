# Node overview

> Last updated: 2026-10-29

How the parts of the uli node fit together on one Mac at M0 and M1, and which
page explains each part. For anyone new to `node/`.

## Context

A node holds one base model in memory, serves requests from it, and trains a
customer's adapter on the same weights whenever no request is waiting (spec
0001, section 1). M0 is one node on one Mac with no hub; the hub, routing and
job API arrive at M2. M1 replaces the M0 serving loop with Darkbloom's EngineV2,
which batches requests and serves several adapters side by side
([design 0004](../design/0004-m1-adapter-serving-on-enginev2.md)).

## Mechanism

```mermaid
flowchart TB
  Req[InferenceRequest] --> Sched[Scheduler: one loop owns the GPU]
  Job[Trainer: one adapter, resumable micro-steps] --> Sched
  Sched -->|serving step: setActive, prefill or decode| Model[Qwen3.5 base model]
  Sched -->|training unit: one piece of a micro-step| Job
  Job -->|withBound, layerwise pieces| Model
  Bank[AdapterBank: adapter arrays and the binding] --> Model
  Job -->|update piece: replace| Bank
  Model --> Vendor[vendored mlx-swift-lm plus patches 0001 and 0002]
```

At M1 the node serves through `EngineScheduler` instead:

```mermaid
flowchart TB
  Req2[InferenceRequest, adapter or base] --> ES[EngineScheduler: cap of 4 adapters, uli queue]
  ES --> Eng[EngineV2: batches rows, one prompt row per step]
  Eng -->|targetForwardWillBegin rows| Obs[Observer: bindRows per forward]
  Obs --> Bank2[AdapterBank: row binding]
  Bank2 --> Model2[Qwen3.5 base model]
  Eng -->|engineDidBecomeIdle| Gate[TrainingGate]
  Gate -->|open| Piece[one Trainer piece on the uli training thread]
  Piece --> Model2
  Store[AdapterStore: LRU in memory and on disk] --> Bank2
```

1. `BaseModel.load` loads the Qwen3.5 artifact through `LLMModelFactory`.
2. `AdapterBank` replaces the target linear layers once with adapter layers
   that share the base weights. Adapters are plain arrays held by the bank; one
   adapter, or none, is bound per forward pass.
3. `Trainer` runs one micro-step at a time as a sequence of pieces (embed, a
   forward piece per layer, head, a backward piece per layer, update). Between
   pieces it is suspended and holds its own state.
4. `Scheduler` runs one thread that does exactly one unit at a time: a serving
   step if a request is waiting or active, else one training piece if a job is
   attached and memory allows, else it waits.
5. `EngineScheduler` (M1) builds one `EngineV2` over the same base. Each
   target forward carries its request ids, so `AdapterBank.bindRows` gives every
   row its own adapter, or none. When the engine goes idle it runs one training
   piece, if `TrainingGate` allows it and no request is outstanding.
6. Three patches to the vendored `mlx-swift-lm` make this possible: `0001`
   routes Qwen3.5's gated-delta layers to their differentiable path in training
   mode, `0002` exposes the model one layer at a time, and `0003` adds the
   engine loop observer.

## Invariants

1. One thread runs all GPU work (`Scheduler.run`).
2. A waiting request runs after at most the piece in progress
   (`Scheduler.nextUnit`, `Trainer.advance`, `EngineScheduler.idleBody`).
3. The base weights exist once and never change; only adapter arrays train
   (`AdapterBank`, `Trainer`).
4. Base requests return the same tokens whether or not a job is attached
   (spec test A5).
5. On `EngineScheduler`, no piece runs while any request is outstanding, and a
   base row is unchanged by adapter rows in its batch (`EngineScheduler.idleBody`,
   `AdapterBank.bindRows`).

## Failure modes

The failure modes of each part are on its own page: the adapter layer and
bank, the trainer and the scheduler.

## Code map

| Part | Code | Explanation |
|---|---|---|
| Base model | `node/Sources/ULINode/BaseModel.swift` (`BaseModel`) | This page |
| Adapter layer and bank | `node/Sources/ULINode/AdapterLayer.swift`, `node/Sources/ULINode/AdapterBank.swift` | [Adapter layer and bank](adapter-layer.md) |
| Trainer | `node/Sources/ULINode/Trainer.swift` (`Trainer.advance`) | [Trainer](trainer.md) |
| Scheduler (M0) | `node/Sources/ULINode/Scheduler.swift` (`Scheduler`) | [Scheduler](scheduler.md) |
| Engine scheduler (M1) | `node/Sources/ULINode/EngineScheduler.swift` (`EngineScheduler`) | [Scheduler](scheduler.md) |
| Training gate | `node/Sources/ULINode/TrainingGate.swift` (`TrainingGate`) | [Scheduler](scheduler.md) |
| Adapter store | `node/Sources/ULINode/AdapterStore.swift` (`AdapterStore`) | [Adapter format](../reference/adapter-format.md) |
| Shared value types | `node/Sources/ULINode/Contract.swift` | [Design 0001](../design/0001-node-m0-seams.md) |
| Measurement | `node/Sources/ULIMeasure/`, `node/Sources/uli-bench/` | [Design 0002](../design/0002-measurement-and-evidence.md) |
| Upstream patches | `patches/mlx-swift-lm/` | [Upstream patches](../../patches/README.md) |

## Related

- [Spec 0001](../specs/0001-uli-v1.md)
- [Design 0003: layer-granular stepping](../design/0003-layer-granular-stepping.md)
- [Design 0004: M1 adapter serving on EngineV2](../design/0004-m1-adapter-serving-on-enginev2.md)
- [Reports](../reports/README.md)
