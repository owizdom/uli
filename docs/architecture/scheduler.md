# Scheduler

> Last updated: 2026-10-27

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
  Training --> Serving: micro-step done, request waiting
  Training --> Training: micro-step done, no request
  Serving --> Waiting: nothing left
  Training --> Waiting: job finished or detached
```

1. `start()` launches one thread that runs `run()`. Only this thread runs model
   forward passes or `Trainer.microStep()`.
2. Each iteration takes one unit under the lock (`nextUnit`): a serving step if
   a request is active or queued, otherwise a micro-step if a trainer is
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
4. A training step (`trainingStep`) runs one `microStep()` and appends its
   report. `ULIError.jobFinished`, or any other error from the trainer,
   detaches the job. A flag marks the step as in flight from the moment
   `nextUnit` chooses it until the report is stored.
5. `detachJob()` clears the trainer and returns at once, so a running
   micro-step still finishes. `detachJobAndWait()` clears the trainer and
   resumes only after the in-flight micro-step has stored its report, which
   the A2 bench uses between arms.
6. `submit` returns a `CompletionHandle` whose `value()` resumes when the
   request finishes. `stop()` lets the current unit finish, ends the thread,
   and fails anything still pending.

## Invariants

1. One thread runs all GPU work, so forward passes never overlap (`run`).
2. A waiting request always runs before the next micro-step, and requests
   submitted before `start()` run before any micro-step (`nextUnit`).
3. The added wait for a request is at most one micro-step, the unit in progress
   when it arrived.
4. Serving runs in eval mode: `run` sets it once, and the trainer restores it
   after every micro-step.
5. Generation stops at `maxTokens` or at a stop token, which is not returned.
6. No micro-step starts unless active memory plus the headroom is under the
   memory limit (`nextUnit`). Serving never checks it.
7. After `detachJobAndWait` returns, no micro-step is in flight and none
   starts until the next `attach`.
8. `submit`, `attach`, `detachJob`, `detachJobAndWait`, `microStepReports` and
   `memorySkips` take the lock and are safe from any thread.

## Failure modes

| Failure | Behavior |
|---|---|
| A serving step throws (for example an unknown adapter) | That request's handle fails; the loop continues |
| A micro-step throws | The job is detached; serving continues |
| `stop()` while requests are queued or active | Their handles fail with a stopped error; later `submit` calls fail at once |
| Memory headroom is short while a job is attached | No micro-step runs, `memorySkips` grows, serving continues, training resumes when memory frees |
| `detachJob` while a micro-step runs | That step still finishes and its report is stored; use `detachJobAndWait` to wait for it |
| `attach` while a job is attached | The new trainer replaces the old one |

## Code map

| Concern | Symbol in `node/Sources/ULINode/Scheduler.swift` |
|---|---|
| Loop and thread | `Scheduler.start`, `Scheduler.run` |
| Choosing the next unit | `Scheduler.nextUnit` |
| Prefill and decode | `Scheduler.servingStep`, `Scheduler.finish` |
| Memory check and skip count | `Scheduler.nextUnit`, `Scheduler.memorySkips` |
| Waiting for a detach | `Scheduler.detachJobAndWait` |
| Training unit | `Scheduler.trainingStep` |
| Waiting on a result | `CompletionHandle.value` |
| Shutdown | `Scheduler.stop`, `Scheduler.failPending`, `Scheduler.failActive` |

## Related

- [Adapter layer and bank](adapter-layer.md)
- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
- [Spec 0001](../specs/0001-uli-v1.md)
