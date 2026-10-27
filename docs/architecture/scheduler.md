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
  Waiting --> Training: trainer attached, no request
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
   attached, otherwise it waits on the condition without spinning.
3. A serving step (`servingStep`) is either the prompt prefill, which creates a
   fresh KV cache with `newCache(parameters:)`, or one greedy decode token.
   Before every forward pass it calls `AdapterBank.setActive` with the request's
   adapter, or `nil` for the base.
4. A training step (`trainingStep`) runs one `microStep()` and appends its
   report. `ULIError.jobFinished`, or any other error from the trainer,
   detaches the job.
5. `submit` returns a `CompletionHandle` whose `value()` resumes when the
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
6. `submit`, `attach`, `detachJob` and `microStepReports` take the lock and are
   safe from any thread.

## Failure modes

| Failure | Behavior |
|---|---|
| A serving step throws (for example an unknown adapter) | That request's handle fails; the loop continues |
| A micro-step throws | The job is detached; serving continues |
| `stop()` while requests are queued or active | Their handles fail with a stopped error; later `submit` calls fail at once |
| `attach` while a job is attached | The new trainer replaces the old one |

## Code map

| Concern | Symbol in `node/Sources/ULINode/Scheduler.swift` |
|---|---|
| Loop and thread | `Scheduler.start`, `Scheduler.run` |
| Choosing the next unit | `Scheduler.nextUnit` |
| Prefill and decode | `Scheduler.servingStep`, `Scheduler.finish` |
| Training unit | `Scheduler.trainingStep` |
| Waiting on a result | `CompletionHandle.value` |
| Shutdown | `Scheduler.stop`, `Scheduler.failPending`, `Scheduler.failActive` |

## Related

- [Adapter layer and bank](adapter-layer.md)
- [Design 0001: node M0 seams](../design/0001-node-m0-seams.md)
- [Spec 0001](../specs/0001-uli-v1.md)
