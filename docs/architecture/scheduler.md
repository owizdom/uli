# Scheduler

> Last updated: 2026-10-29

How the node shares the GPU between serving requests and training an adapter,
so training only uses the gaps. Covers the M0 `Scheduler` and the M1
`EngineScheduler`. For people changing `node/Sources/ULINode/Scheduler.swift`,
`node/Sources/ULINode/EngineScheduler.swift` or
`node/Sources/ULINode/TrainingGate.swift`.

## Context

Training and serving use the same resident base model and the same GPU. A
second process would contend for the GPU (Darkbloom issue #1116), so the node
runs both from one loop that decides, unit by unit, what the GPU does next
(spec 0001, section 4.2). The M0 `Scheduler` serves one request at a time and
stays frozen for `uli-bench --engine m0`. The M1 `EngineScheduler` hands
requests to Darkbloom's EngineV2, which batches them, and trains from the
engine's idle branch ([design 0004](../design/0004-m1-adapter-serving-on-enginev2.md)).

## Mechanism

### M0 Scheduler

```mermaid
stateDiagram-v2
  [*] --> Waiting
  Waiting --> Serving: request queued or active
  Waiting --> Training: trainer attached, no request, memory headroom
  Serving --> Serving: request still generating, or another queued
  Serving --> Training: no request left, trainer attached
  Training --> Serving: piece done, request waiting (micro-step suspended)
  Serving --> Training: no request left, suspended micro-step resumes
  Training --> Training: piece done, no request
  Training --> Serving: micro-step done, request waiting
  Serving --> Waiting: nothing left
  Training --> Waiting: job finished or detached
```

1. `start()` first sets MLX's buffer cache limit (`Memory.cacheLimit`) to the
   `mlxCacheLimitBytes` parameter of `Scheduler.init`, 1 GiB by default
   (`Scheduler.defaultMLXCacheLimitBytes`, design 0003, amendment 12; the
   [cache-cap report](../reports/2026-10-28-a2-cache-cap.md) measured it). A nil
   value leaves the global as it was. The limit is process wide, so the last
   scheduler to start wins. Then it launches one thread that runs `run()`. Only this thread runs model
   forward passes or `Trainer.advance`.
2. Each iteration takes one unit under the lock (`nextUnit`): a serving step if
   a request is active or queued, otherwise a training unit if a trainer is
   attached and the memory check passes, otherwise it waits on the condition.
   The memory check requires MLX active memory plus the training headroom to
   stay under MLX's memory limit. The headroom is the `trainingHeadroomBytes`
   parameter of `Scheduler.init`, 1.5 GB by default (the A3 run measured a
   1.19 GB peak increase). When the check fails the loop counts the skip in
   `memorySkips`, waits at most 50 ms, and checks again, so training resumes
   once memory frees and a request still wakes the loop at once.
3. A serving step (`servingStep`) is either the prompt prefill, which creates a
   fresh KV cache with `newCache(parameters:)`, or one greedy decode token.
   Before every forward pass it calls `AdapterBank.setActive` with the request's
   adapter, or `nil` for the base.
4. A training unit (`trainingStep`) is one `Trainer.advance` call, which runs
   pieces of a micro-step (design 0003). Its `shouldYield` closure takes the
   lock and returns true when a request is active or queued, when a stop was
   requested, or when the job was detached. `advance` asks it after every piece
   but the last, and the last piece is the end-of-step update, so a request
   waits for at most one piece, the update included. The lock is not held
   while `advance` runs. A nil result leaves the micro-step suspended in the
   trainer and the loop serves; the next training unit resumes it. A report is
   appended when a micro-step ends. `ULIError.jobFinished`, or any other error
   from the trainer, detaches the job. A flag marks the unit as in flight from
   the moment `nextUnit` chooses it until its result is stored.
5. `detachJob()` clears the trainer and returns at once; the piece in flight
   still finishes. `detachJobAndWait()` clears the trainer and resumes only
   after the in-flight unit has returned, which the A2 bench uses between arms.
   Because detaching makes `shouldYield` true, that is at most one piece. The
   suspended micro-step of a detached job is discarded
   (`Trainer.discardSuspended`): no update, no report, no counter change. A
   trainer that is detached, or replaced by `attach` of a different trainer,
   goes on a pending-discard list under the lock. `nextUnit` drains that list
   at the top of every pass and calls `discardSuspended` on the loop thread, so
   a micro-step suspended when no piece is in flight is dropped before the next
   unit, and a caller's thread never releases MLX arrays.
6. `submit` returns a `CompletionHandle` whose `value()` resumes when the
   request finishes. `stop()` lets the current unit finish, ends the thread,
   and fails anything still pending.

### EngineScheduler

```mermaid
sequenceDiagram
  participant C as caller thread
  participant Q as engine queue
  participant T as uli training thread
  Q->>Q: engineStep: no work, not draining
  Q->>T: engineDidBecomeIdle: gate passes, one piece
  C->>Q: submit R (queued behind the piece)
  T-->>Q: piece done, return true
  Q->>Q: scheduleNextStep, behind R's enqueue
  Q->>Q: engineStep: R is planned and run
```

1. `EngineScheduler.init` builds one `EngineV2` over the resident base:
   contiguous KV backend (`kvBytes`), `CBv2DefaultSampler`, the text
   detokenizer, no MTP, no prefix cache, and `maxPrefillRowsPerStep` 1. It
   accepts `Qwen35Model` and `Qwen35TextModel` and throws
   `ULIError.invalidConfig` for any other model. The `Observer` is passed to
   `EngineV2.init` as its `loopObserver` (patch `0003`).
2. `start()` sets `Memory.cacheLimit` as the M0 scheduler does and launches the
   training thread, a uli `Thread` with a 16 MiB stack that sleeps on a
   semaphore.
3. `submit` and `stream` validate the request under the lock: a stopped node,
   a duplicate live id, a missing adapter, an adapter attached to the trainer,
   or a node that failed closed all refuse here. An accepted request is counted
   as outstanding, logged as `submit`, and given to `EngineV2.submit` with
   temperature from the request, `prefixCacheEnabled` false and its stop
   tokens. A consumer task reads the event stream. `Completion.tokens` is cut
   at the first stop token, which is not included.
4. At most `maxAdaptersPerBatch` distinct adapters are outstanding in the
   engine. A request that would add a fifth waits in uli's own FIFO queue. When
   a request finishes, `drainWaiting` hands over the oldest waiting request
   whose adapter now fits. Base requests never wait.
5. Adapters are pinned and loaded before a request reaches the engine. When a
   request fits the cap, `admit` pins its adapter. A resident adapter is pinned
   at once. A non-resident one is loaded on the caller's thread if the node has
   not started and the engine is empty, and otherwise waits in uli's `loading`
   list. `loadOne` loads it on the training thread, logged as `adapterLoad`, at
   the next idle call or at the next forward boundary, whichever comes first:
   `targetForwardDidEnd` runs at most one load while the engine queue waits, so
   continuous load cannot starve it (design 0004, amendment 4). The request is
   then handed to the engine from the drain queue, never from an idle call or a
   bracket. A cap-blocked request waits unpinned. `targetForwardWillBegin(rows:)`
   receives the request ids of the forward in row order and only binds: it calls
   `AdapterBank.bindRows` with the adapter of each row, or binds nothing when
   every row is base. `targetForwardDidEnd()` clears the rows, reads
   `takeRowFault()`, then runs the pending load.
6. `engineDidBecomeIdle()` runs at most one training piece. It refuses when the
   node is stopping, no unfinished trainer is attached, any request is
   outstanding, or `TrainingGate.check()` returns a reason. A refused gate
   counts one skip for its reason in `gateSkips` and waits 50 ms before the
   next check. Otherwise it marks a piece in flight, logs `pieceStart`, hands
   `Trainer.advance(shouldYield: { true })` to the training thread, blocks the
   engine queue until it returns, logs `pieceEnd`, and returns true. The idle
   call makes no EngineV2 call; cancels it needs go to the drain queue. The
   engine then schedules its next step behind any request that arrived during
   the piece.
7. `detachJob` and a replacing `attach` put the old trainer on a discard list.
   The engine queue drops its suspended micro-step at the next idle call or
   forward, or right after the piece in flight. `detachJobAndWait` resumes
   after that drop.
8. While a trainer is attached, its adapter is pinned in the store if the store
   holds it, so loading other adapters cannot evict it. The pin is released on
   detach, replace, job end and `stop()`.
9. `stop()` marks the node stopping, awaits `EngineV2.shutdown()`, fails every
   record still live with `ULIError.stopped`, unpins their adapters and the
   trainer's, ends the training thread and drops any suspended micro-step.
   Construction refuses a store whose `maxResident` is below
   `maxAdaptersPerBatch` plus 1, because the trainer pins one slot.

#### Hosted mode

`EngineScheduler(hosting:)` builds no engine. The host (a Darkbloom provider
running `EngineV2`) passes `loopObserver` to its `EngineV2.init`, calls
`attachEngine(_:)` once, then `start()`. The scheduler answers the same idle,
forward-begin and forward-end calls as in owned mode.

1. The host submits to the engine. `submit` and `stream` fail at once with
   `ULIError.invalidConfig`. `attachEngine` on an owned scheduler, or a second
   call on a hosted one, throws `invalidConfig`.
2. `admitHosted(_:)` refuses a stopped node, a node that failed closed
   (`adapterRowMismatch`), the trainer's adapter (`adapterNotServable`), an
   invalid id and a missing adapter. It then waits for room: at most
   `maxAdaptersPerBatch` distinct adapters hold an admission. A resident
   adapter is pinned at once. A non-resident one is loaded on the caller's
   thread before `start()`, and afterwards on the training thread at the next
   idle call or forward boundary (`loadOne`), recorded in `loadDurationsNanos`
   before the admit returns.
3. `bindHosted(_:adapter:)` runs before each engine submit. It consumes one
   admission for the adapter, and rebinding an id returns the old binding's
   admission. `unbindHosted(_:)` removes the binding and returns its admission.
   `releaseHosted(_:)` returns an admission no request consumed. Returning an
   admission unpins the adapter and wakes waiting admits.
4. `queueDepth` is bound requests plus waiting admits. A bound request counts
   as outstanding, so no training piece or `runOnIdle` closure runs while any
   binding exists.
5. `start()` leaves `Memory.cacheLimit` alone. `cancel(_:)` cancels a bound id
   at the engine, off the idle call.
6. A row fault or an unbracketed forward cancels the bound adapter requests at
   the engine and refuses later admits; base rows continue.
7. `stop()` stops training, fails waiting admits with `ULIError.stopped`, drops
   bindings and pins, and never calls `EngineV2.shutdown`. The host keeps
   serving base requests.

### TrainingGate

`TrainingGate.check()` runs before every piece and returns nil or the first
reason that refuses. `TrainingGate.live()` reads `SystemProbe`.

| Reason | Refuses when |
|---|---|
| `mlxHeadroom` | MLX active memory plus `headroomBytes` (1.5 GB) reaches `Memory.memoryLimit` |
| `unreadable` | pressure, free bytes or the swap-out counter is unavailable |
| `criticalPressure` | `kern.memorystatus_vm_pressure_level` is 4 (critical) |
| `warningLowAvailable` | the level is 2 (warning) and available bytes are under `minAvailableFractionOnWarning` (0.20) of physical memory; available bytes are free, inactive, speculative and purgeable pages. A warning with no available reading is `unreadable`. Normal pressure (1) trains whatever is available |
| `lowFree` | free bytes are below `minFreeBytes`; the init default is 1 GiB, and `live()` passes 0, which turns the check off |
| `swapping` | the swap-out counter rose within `swapQuietSeconds` (10) |

`check()` logs one line when the gate starts refusing or the reason changes, naming the
reason and every input, and one line when training is allowed again; `live()` writes it to
standard error. The gate tracks the swap-out counter on every call, so a rise is seen even when
an earlier reason refused first. `live()` sets `minFreeBytes` to 0 because macOS free
memory excludes reclaimable cache and read under 1 GiB with the base resident. Serving
is never gated.

## Invariants

M0 `Scheduler`:

1. One thread runs all GPU work, so forward passes never overlap (`run`).
2. A waiting request always runs before the next micro-step, and requests
   submitted before `start()` run before any micro-step (`nextUnit`).
3. The added wait for a request is at most one piece of a micro-step, the unit
   in progress when it arrived. The end-of-step update is a piece, so it is
   covered (`trainingStep`, `Trainer.advance`).
4. Serving runs in eval mode: `run` sets it once, and the trainer restores it
   after every piece.
5. Generation stops at `maxTokens` or at a stop token, which is not returned.
6. No training unit starts unless active memory plus the headroom is under the
   memory limit (`nextUnit`). Serving never checks it.
7. After `detachJobAndWait` returns, no piece is in flight and none starts
   until the next `attach`. A micro-step suspended for the detached job, or for
   a trainer replaced by `attach`, is discarded by the loop thread before its
   next unit (`nextUnit`), not necessarily before the call returns.
8. After `start()` returns, `Memory.cacheLimit` equals `mlxCacheLimitBytes`
   unless that is nil, in which case `start()` has not touched it (`start`).
9. `submit`, `attach`, `detachJob`, `detachJobAndWait`, `microStepReports` and
   `memorySkips` take the lock and are safe from any thread.

`EngineScheduler`:

1. The idle call runs only on an idle, non-draining engine, and runs at most
   one piece (`EngineScheduler.idleBody`, patch `0003`).
2. No piece starts while a request is outstanding. The check and the piece
   start share one critical section with `submit`'s increment, so a submit
   that races the idle check either blocks the piece or waits behind it
   (`EngineScheduler.idleBody`, `EngineScheduler.enqueue`).
3. A request that arrives mid-piece runs before the next piece, because the
   engine queue is FIFO and the node counts it outstanding at once.
4. After each idle call the model is in eval mode and the bank holds no
   binding (`EngineScheduler.idleBody`, `EngineScheduler.didEnd`).
5. At most `maxAdaptersPerBatch` distinct adapters are outstanding in the
   engine, and an outstanding request's adapter is pinned in the store from
   hand-over until it ends (`EngineScheduler.register`, `EngineScheduler.admit`,
   `EngineScheduler.complete`). No adapter load runs on the engine queue.
6. An adapter attached to the trainer cannot be served
   (`EngineScheduler.enqueue`).
7. A row mismatch or an unbracketed forward fails the adapter requests and
   keeps base requests served (`EngineScheduler.didEnd`,
   `EngineScheduler.failAdapterRequestsClosed`).
8. No piece starts while the gate refuses (`EngineScheduler.idleBody`).
9. A request ends once: a recorded failure wins over the engine's outcome, and
   a stopped node reports `ULIError.stopped` for anything the shutdown cut
   short (`EngineScheduler.complete`).
10. A `runOnIdle` closure runs on the training thread, after any adapter load
    and before a piece, only on a started node that is not stopping and has no
    request outstanding. At most one closure or one piece runs per idle call,
    so a closure never overlaps a forward or a piece. Closures run oldest
    first. The caller resumes once the next idle call has chosen its work, so
    a following piece has already started. `stop()` fails the queued closures
    with `ULIError.stopped`
    (`EngineScheduler.runIdleJob`, `EngineScheduler.runOnIdle`).
11. `queueDepth` is the count of requests submitted and not yet ended,
    including those waiting in the node's own queue.
12. `jobEnd(of:)` is nil while the trainer is attached and unfinished. It is
    `.finished` once the last micro-step ran, and `.failed` with a message
    naming the adapter when a piece threw (`EngineScheduler.idleBody`).

## Failure modes

M0 `Scheduler`:

| Failure | Behavior |
|---|---|
| A serving step throws (for example an unknown adapter) | That request's handle fails; the loop continues |
| A piece throws | The job is detached and its suspended micro-step dropped; serving continues |
| `stop()` while requests are queued or active | Their handles fail with a stopped error; later `submit` calls fail at once |
| Memory headroom is short while a job is attached | No micro-step runs, `memorySkips` grows, serving continues, training resumes when memory frees |
| `detachJob` while a piece runs | That piece finishes, then the micro-step is dropped with no report; use `detachJobAndWait` to wait for it |
| A request arrives mid micro-step | The micro-step is suspended after the current piece, the request is served, and training resumes at the next piece |
| `attach` while a job is attached | The new trainer replaces the old one, and the old one's suspended micro-step is discarded on the loop thread; attaching the same trainer again keeps it |

`EngineScheduler`:

| Failure | Behavior |
|---|---|
| `EngineV2.submit` throws (capacity, full queue, shutdown) | The handle fails with `ULIError.engineRefused`; the outstanding count and pin are released |
| A request names the trainer's adapter | `ULIError.adapterNotServable`, at `submit` |
| A request names an adapter the store lacks | `ULIError.unknownAdapter`, at `submit` |
| The adapter fails to load (corrupt file, cache full) | That request fails with the store's error before it reaches the engine |
| A wrapped layer sees a batch size that differs from the bound rows | Rows run as base; at `targetForwardDidEnd` every adapter request of that forward fails with `ULIError.adapterRowMismatch`; base requests continue |
| `EngineV2.untargetedForwardCount` rises above 0 | Every outstanding adapter request fails with `adapterRowMismatch` and new adapter requests are refused until restart; base serving continues |
| The gate refuses | No piece runs, `gateSkips` counts the reason, serving continues |
| `stop()` with requests live | Their handles fail with `ULIError.stopped`; a later `submit` fails at once |
| A trainer's piece throws | The job is dropped with its suspended micro-step and serving continues |

## Code map

M0 `Scheduler`, in `node/Sources/ULINode/Scheduler.swift`:

| Concern | Symbol |
|---|---|
| Loop and thread | `Scheduler.start`, `Scheduler.run` |
| Cache cap | `Scheduler.init`, `Scheduler.defaultMLXCacheLimitBytes`, `Scheduler.start` |
| Choosing the next unit | `Scheduler.nextUnit` |
| Prefill and decode | `Scheduler.servingStep`, `Scheduler.finish` |
| Memory check and skip count | `Scheduler.nextUnit`, `Scheduler.memorySkips` |
| Waiting for a detach | `Scheduler.detachJobAndWait` |
| Discarding suspended micro-steps | `Scheduler.discards`, `Scheduler.nextUnit`, `Trainer.discardSuspended` |
| Training unit and yield rule | `Scheduler.trainingStep` |
| Waiting on a result | `CompletionHandle.value` |
| Shutdown | `Scheduler.stop`, `Scheduler.failPending`, `Scheduler.failActive` |

`EngineScheduler` and the gate:

| Concern | Symbol |
|---|---|
| Engine construction | `EngineScheduler.init` in `node/Sources/ULINode/EngineScheduler.swift` |
| Submission, cap and waiting queue | `EngineScheduler.enqueue`, `EngineScheduler.admit`, `EngineScheduler.drainWaiting`, `EngineScheduler.complete` |
| Adapter load and pins | `EngineScheduler.loadOne`, `EngineScheduler.markAcquired`, `EngineScheduler.releaseTrainerPin`, `AdapterStore.pinIfResident` |
| Streaming and cancel | `EngineScheduler.stream`, `EngineScheduler.cancel`, `EngineScheduler.consume` |
| Row binding | `EngineScheduler.willBegin`, `EngineScheduler.didEnd`, `AdapterBank.bindRows` |
| Fail closed | `EngineScheduler.failAdapterRequestsClosed`, `EngineScheduler.fail` |
| Idle call and one piece | `EngineScheduler.idle`, `EngineScheduler.idleBody`, `EngineScheduler.trainingLoop` |
| Closures at idle | `EngineScheduler.runOnIdle`, `EngineScheduler.runIdleJob` |
| Queue depth and job end | `EngineScheduler.queueDepth`, `EngineScheduler.jobEnd(of:)`, `JobEnd` |
| Detach and discard | `EngineScheduler.detachJobAndWait`, `EngineScheduler.processDiscards` |
| Shutdown | `EngineScheduler.stop` |
| Hosted admission and bindings | `EngineScheduler.init(hosting:)`, `attachEngine`, `admitHosted`, `releaseHosted`, `bindHosted`, `unbindHosted`, `dropAdmission`, `drainAdmitWaiters` |
| Test seams | `EngineScheduler.eventLog`, `testPieceHook`, `testIdleEndHook`, `testForceUntargetedForwards` |
| Gate | `TrainingGate.check`, `TrainingGate.live` in `node/Sources/ULINode/TrainingGate.swift` |

## Related

- [Trainer](trainer.md)
- [Design 0003: layer-granular stepping](../design/0003-layer-granular-stepping.md)
- [Adapter layer and bank](adapter-layer.md)
- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
- [Design 0004: M1 adapter serving on EngineV2](../design/0004-m1-adapter-serving-on-enginev2.md)
- [Spec 0001](../specs/0001-uli-v1.md)
