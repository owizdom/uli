# Scheduler

> Last updated: 2026-10-28

How the node's one loop shares the GPU between serving requests and training
an adapter, so training only uses the gaps. For people changing
`node/Sources/ULINode/Scheduler.swift`.

## Context

Training and serving use the same resident base model and the same GPU. A
second process would contend for the GPU (Darkbloom issue #1116), so the node
runs both from one loop that decides, unit by unit, what the GPU does next
(spec 0001, section 4.2). M0 serves one request at a time; continuous batching
arrives with EngineV2 at M1.

## Mechanism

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

## Invariants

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

## Failure modes

| Failure | Behavior |
|---|---|
| A serving step throws (for example an unknown adapter) | That request's handle fails; the loop continues |
| A piece throws | The job is detached and its suspended micro-step dropped; serving continues |
| `stop()` while requests are queued or active | Their handles fail with a stopped error; later `submit` calls fail at once |
| Memory headroom is short while a job is attached | No micro-step runs, `memorySkips` grows, serving continues, training resumes when memory frees |
| `detachJob` while a piece runs | That piece finishes, then the micro-step is dropped with no report; use `detachJobAndWait` to wait for it |
| A request arrives mid micro-step | The micro-step is suspended after the current piece, the request is served, and training resumes at the next piece |
| `attach` while a job is attached | The new trainer replaces the old one, and the old one's suspended micro-step is discarded on the loop thread; attaching the same trainer again keeps it |

## Code map

| Concern | Symbol in `node/Sources/ULINode/Scheduler.swift` |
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

## Related

- [Trainer](trainer.md)
- [Design 0003: layer-granular stepping](../design/0003-layer-granular-stepping.md)
- [Adapter layer and bank](adapter-layer.md)
- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
- [Spec 0001](../specs/0001-uli-v1.md)
