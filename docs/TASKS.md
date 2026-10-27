# Tasks

> Last updated: 2026-10-27

Tracks for the current wave, each with the files it alone may write.
[Spec 0001](specs/0001-uli-v1.md) was approved on 2026-10-27. Wave 0 (scouts) is done;
its answers are in [the wave 0 report](reports/2026-10-27-wave0-scout-answers.md).

## Wave 1: bootstrap and seam contract

| Track | Scope | Owned files |
|---|---|---|
| B1 | Vendor checkout of `mlx-swift-lm` at the pin, patch application, `mlx.metallib` build | `scripts/bootstrap.sh`, `patches/mlx-swift-lm/0001-*.patch`, `docs/developer/build.md` |
| C1 | M0 seam contract: the node's public types and signatures the tests target | `docs/design/0001-node-m0-seams.md`, `node/Package.swift`, `node/Sources/ULINode/Contract.swift` |

## Wave 2: M0 failing tests

| Track | Scope | Owned files |
|---|---|---|
| T1 | A1, A2, A3, A5, A6 as Swift Testing suites, the training-path test for patch 0001, and the tripwire | `node/Tests/**`; the test-target entries in `node/Package.swift`; `scripts/test-node.sh` |
| T2 | Banking77 fetch at `57ec275d` and the fixed stratified splits | `demo/banking77/**` |

## Wave 3: M0 implementation

| Track | Scope | Owned files |
|---|---|---|
| I1 | Scheduler loop and request queue | `node/Sources/ULINode/Scheduler*.swift` |
| I2 | Adapter layer and active-adapter switch | `node/Sources/ULINode/Adapter*.swift` |
| I3 | Trainer micro-step, gradient accumulation, data loader | `node/Sources/ULINode/Trainer*.swift`, `node/Sources/ULINode/Dataset*.swift` |
| I4 | `uli-bench` harness and load generator | `node/Sources/uli-bench/**` |
