# Tasks

> Last updated: 2026-10-27

Tracks for the current wave, each with the files it alone may write.
[Spec 0001](specs/0001-uli-v1.md) was approved on 2026-10-27; wave 0 is running.

## Wave 0: scouts (read-only)

| Track | Question | Writes |
|---|---|---|
| S1 | Spec section 10, questions 1 and 6: training-mode gated delta, per-call adapter switching | `docs/reports/` (scout report S1) |
| S2 | Question 2: smallest EngineV2 driver from public API | `docs/reports/` (scout report S2) |
| S3 | Questions 3 and 4: artifact load on 16 GB, one-step training control; how a standalone SwiftPM package builds against the pins | `docs/reports/` (scout report S3) |
| S4 | Question 5: Banking77 license and splits | `docs/reports/` (scout report S4) |

## Wave 1: M0 failing tests

| Track | Scope | Owned files |
|---|---|---|
| T1 | A1, A2, A3, A5, A6 as Swift Testing suites plus the tripwire | `node/Tests/**`, `node/Package.swift` |
| T2 | Banking77 fetch and fixed splits | `demo/banking77/**` |

## Wave 2: M0 implementation

| Track | Scope | Owned files |
|---|---|---|
| I1 | Scheduler loop and request queue | `node/Sources/ULINode/Scheduler*.swift` |
| I2 | Adapter layer and active-adapter switch | `node/Sources/ULINode/Adapter*.swift` |
| I3 | Trainer micro-step, gradient accumulation, data loader | `node/Sources/ULINode/Trainer*.swift`, `node/Sources/ULINode/Dataset*.swift` |
| I4 | `uli-bench` harness and load generator | `node/Sources/uli-bench/**` |
