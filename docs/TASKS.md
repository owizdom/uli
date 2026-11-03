# Tasks

> Last updated: 2026-11-03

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

Ordered by dependency: 3a (done), then I3 and I1 in parallel in worktrees under
`~/Desktop/code/uli-wt/`, then I4, which needs both.

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 3a, done | I2 | `BaseModel`, `AdapterBank`, the adapter layer, the internal seam | `node/Sources/ULINode/BaseModel.swift`, `AdapterBank.swift`, `AdapterLayer.swift` |
| 3b, done | I3 | `Trainer`: micro-step, gradient accumulation, data | `node/Sources/ULINode/Trainer.swift` |
| 3b, done | I1 | `Scheduler`, `CompletionHandle`, greedy generation | `node/Sources/ULINode/Scheduler.swift` |
| 3c | I4 | Measurement per [design 0002](design/0002-measurement-and-evidence.md): evidence bundles and the A1, A2, A3 runs | `node/Sources/ULIMeasure/**`, `node/Sources/uli-bench/**`, `node/Tests/ULIMeasureTests/**` |

## Wave 4: M0 review and measurement

| Track | Scope | Writes |
|---|---|---|
| R1 | Independent review of `node/Sources/ULINode/` against spec 0001 and design 0001, in scope per the review gate | Findings to the orchestrator; fixes go to a new implementer track |
| M1 | `uli-bench` runs `a3-memory`, `a1-learning`, `a2-serving` on the development Mac | Evidence bundles under `docs/reports/evidence/`, one report each |

## Wave 5: layer-granular stepping (design 0003)

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 5a, done | P | Patch `0002` (`LayerwiseLanguageModel`) with its composition test, in a private library clone | `patches/mlx-swift-lm/0002-*.patch`, `node/Tests/ULINodeTests/LayerwiseTests.swift` |
| 5b, done | T3 | Failing tests for `Trainer.advance`: piecewise gradients equal whole-step gradients, a request starts after at most one piece, determinism with serving between pieces | `node/Tests/ULINodeTests/AdvanceTests.swift` |
| 5c, done | I5 | `Trainer.advance`, the scheduler's training unit, the report fields | `node/Sources/ULINode/Trainer.swift`, `Scheduler.swift`, `Contract.swift` (report fields only), the trainer and scheduler architecture pages |

Constraint during any measurement run: no builds or test runs on the machine.

| Track | Scope | Writes |
|---|---|---|
| R2 | Independent read-only review of wave 5 and the A2 measurement change against spec 0001 and designs 0001 to 0003 | Findings to the orchestrator |

## Wave 6: M0 close

| Step | Scope | Writes |
|---|---|---|
| 6a | A1 learning run | Evidence bundle and report |
| 6b | A2 re-run without and with `--cache-limit-mb`, with piece kinds | Evidence bundles and one report |
| 6c | M0 go or no-go report against spec 0001 sections 7 and 8 | `docs/reports/` |

## Wave 7: M0 levers

| Step | Scope | Owned files |
|---|---|---|
| 7a, F7 | Head on completion positions, default cache cap, tests first | `node/Sources/ULINode/Trainer.swift`, `Scheduler.swift`, `node/Sources/uli-bench/**`, tests, trainer and scheduler pages |
| 7b | A2 run, then A1 tuning round 1 (2 epochs) overnight | Evidence bundles and reports |
| 7c, F8 | System-wide sample fields, per-arm system summary and A1 misses (design 0002 amendments 4 to 8), tests first | `docs/design/0002-measurement-and-evidence.md`, `node/Sources/ULIMeasure/Sampler.swift`, new `node/Sources/ULIMeasure/System.swift`, `node/Sources/uli-bench/A1.swift`, `A2.swift`, `node/Tests/ULIMeasureTests/**`, `docs/developer/measure.md` |
| 7d | A2 and A1 reports from the overnight runs, updated go or no-go | `docs/reports/`, README, journal |

## Wave 8: A2 tail (M0 must pass before M1, approver decision 2026-10-28)

| Step | Scope | Owned files |
|---|---|---|
| 8a, F9 | Sublayer pieces and piece timing (design 0003 amendments 13 to 15), tests first; patch 0002 regenerated | `patches/mlx-swift-lm/0002-layerwise-language-model.patch`, `node/Sources/ULINode/Contract.swift`, `Trainer.swift`, `node/Sources/uli-bench/A2.swift`, node tests, trainer page |
| 8b | A2 with F8 and F9; its piece events are the piece profile | Evidence bundles and report |
| 8c, design | Gated-delta mixer backward split by time: design 0003 amendments 16 to 22, approved 2026-10-28 | `docs/design/0003-layer-granular-stepping.md` |
| 8c, T4 | Parked 2026-10-28, tests written on `owizdom/t4-recurrence-chunk`, not compiled. Failing tests R1 to R3, L1 to L4, P1 to P4, G1, G2, O1, V1 to V4 of amendments 16 to 22 | New `node/Tests/ULINodeTests/RecurrenceChunkTests.swift`; the P tests appended to `node/Tests/ULINodeTests/LayerwiseTests.swift` |
| 8c, F11 | Parked 2026-10-28, not started. Mixer stages in patch 0002, `recurrenceChunk`, the time-chunked backward plan and its labels, `--recurrence-chunk` (amendments 16 to 22), after T4; patch 0002 regenerated | `patches/mlx-swift-lm/0002-layerwise-language-model.patch`, `patches/README.md`, `node/Sources/ULINode/Contract.swift`, `Trainer.swift`, `node/Sources/uli-bench/**`, `docs/architecture/trainer.md`, `docs/developer/measure.md` |
| 8d, F10 | Learning-rate decay over the last epochs, `--decay-epochs`, adapter saved after A1 (A1 round 2, journal 2026-10-28), tests first | `node/Sources/ULINode/Contract.swift`, `Trainer.swift`, `node/Sources/uli-bench/**`, `node/Tests/ULINodeTests/LearningRateDecayTests.swift`, trainer and measure pages |
| 8e | A1 round 2 (3 epochs, decay over epoch 3) at `2cd5cbba`: A1 passes, +17.4 | Evidence bundle and report |
| 8g | A2 at `4b11c5eb` with 5.8 GiB free: every verdict passes, longest piece p99 0.136 s | Evidence bundle and report |
| 8h | Repeat of 8g on a quiet machine, the approver's condition for closing M0 | Evidence bundle and report |
| 8f | Parked with F11. A2 with F11 at `--recurrence-chunk 32`, other applications closed, free memory recorded before the run; piece events by stage and chunk | Evidence bundle and report |

## M1: adapter serving on EngineV2 (design 0004)

[Design 0004](design/0004-m1-adapter-serving-on-enginev2.md) is Proposed; no
track below starts before the approver accepts it. Track IDs continue the
series above. The milestone is written M1 in full words in prose, never as a
bare track ID, because wave 4 already has a track named M1.

### Wave 9: M1 seam contract

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 9a | C2 | Done 2026-10-29, merged `0efe522`. Design 0004 section 10 as compiling stubs; patch `0003` with the protocol, the `EngineV2.init` parameter and the counter, and no call sites; `uli-node` and `ULINodeHTTPTests` targets; `ULINode` depends on `ULIMeasure` | `node/Sources/ULINode/Contract.swift`, new `node/Sources/ULINode/EngineScheduler.swift`, `TrainingGate.swift`, `AdapterStore.swift` (stubs only), `node/Sources/uli-node/main.swift` (stub), `node/Package.swift`, `patches/mlx-swift-lm/0003-engine-loop-observer.patch`, `scripts/bootstrap.sh` (patch list only) |

### Wave 10: M1 failing tests

Five test-writer tracks in parallel, after 9a. Each test fails on
`unimplemented` or on the missing call sites, never on a compile error.

| Track | Scope | Owned files |
|---|---|---|
| T5 | Done 2026-10-29 on `owizdom/t5-t9-m1-tests` (`f2a2b8f`). N1 to N7, patch `0003` | New `node/Tests/ULINodeTests/PatchLoopObserverTests.swift` |
| T6 | Done 2026-10-29 on `owizdom/t5-t9-m1-tests` (`f2a2b8f`). N8 to N18, rows, store, format, export | New `node/Tests/ULINodeTests/AdapterRowsTests.swift`, `AdapterStoreTests.swift` |
| T7 | Done 2026-10-29 on `owizdom/t5-t9-m1-tests` (`f2a2b8f`). N19 to N32, driver and gate, A6 on EngineV2 | New `node/Tests/ULINodeTests/EngineSchedulerTests.swift`, `TrainingGateTests.swift`, `EngineTinySupport.swift` |
| T8 | Done 2026-10-29 on `owizdom/t5-t9-m1-tests` (`f2a2b8f`). A4, A5v2, A5b, A3v2 on the real model | New `node/Tests/ULIAcceptanceTests/AcceptanceV2Tests.swift`, `AcceptanceV2Support.swift` |
| T9 | Done 2026-10-29 on `owizdom/t5-t9-m1-tests` (`f2a2b8f`). N33 to N38, HTTP | `node/Tests/ULINodeHTTPTests/**` |

### Wave 11: M1 implementation

Ordered by dependency: 11a in parallel in worktrees under
`~/Desktop/code/uli-wt/`, then 11b, then 11c in parallel. Implementers
change bodies, never the signatures 9a wrote.

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 11a | F12 | Done 2026-10-29, on `owizdom/m1-int` (`0bb4cad`). Patch `0003` call sites: idle branch, `targetForward` bracket, `checkedModelForward` counter; T5 green | `patches/mlx-swift-lm/0003-engine-loop-observer.patch`, `patches/README.md` |
| 11a | F13 | Done 2026-10-29, on `owizdom/m1-int` (`0bb4cad`). Row binding in the adapter layer and bank, `AdapterStore`, the format, export; T6 green | `node/Sources/ULINode/AdapterLayer.swift`, `AdapterBank.swift`, `AdapterStore.swift`, new `docs/reference/adapter-format.md`, `docs/reference/README.md`, `docs/architecture/adapter-layer.md` |
| 11b | F14 | Done 2026-10-29, on `owizdom/m1-int` (`ea86ccf`), after three review rounds. `EngineScheduler`, the observer, the training thread, `TrainingGate`; T7 and T8 green | `node/Sources/ULINode/EngineScheduler.swift`, `TrainingGate.swift`, `docs/architecture/scheduler.md`, `docs/architecture/overview.md` |
| 11c | F15 | Done 2026-10-29, on `owizdom/m1-int` (`ab2e738`). `uli-node` over `MLXLMServer` (Hummingbird fallback if it does not build); T9 green | `node/Sources/uli-node/**`, new `docs/reference/node-api.md`, new `docs/developer/run-node.md`, `docs/developer/README.md` |
| 11c | F16 | Done 2026-10-29, on `owizdom/m1-int` (`b04db90`). `uli-bench --engine` with `m0` or `v2`, the `a1-grade` and `a1-equivalence` runs and the A2 and A3 runs on EngineV2, the evidence fields of design 0004 section 8.2, with `ULIMeasureTests` for every new summary field first | `node/Sources/uli-bench/**`, `node/Sources/ULIMeasure/**`, `node/Tests/ULIMeasureTests/**`, `docs/developer/measure.md` |

### Wave 12: M1 review, measurement and close

Constraint during any measurement run: no builds or test runs on the machine.

| Step | Track | Scope | Writes |
|---|---|---|---|
| 12a, done | R3 | Independent read-only review of waves 9 to 11 against spec 0001 (G7, G8, section 4.7) and design 0004, in scope per the review gate | Findings to the orchestrator; fixes go to a new F track with a regression test |
| 12b, done | | `scripts/test-node.sh` full run, including `ULIAcceptanceTests` (A4, A5v2, A5b, A3v2) | Run log with SHA in the journal |
| 12c, done | | A2 pilot on EngineV2: two 2-minute arms at 0.5 requests per second (design 0004, open question 1) | Evidence bundle; the approver decides before 12d |
| 12d, done | | A3 and A2 on EngineV2, other applications closed, free memory recorded | Evidence bundles and one report |
| 12e, done | | A1 on EngineV2: grade the saved round-2 adapter (`a1-grade`) and the 200-micro-step equivalence check (`a1-equivalence`), design 0004 section 8.1 | Evidence bundles and report |
| 12f, done | | M1 close against spec 0001 section 6 | `docs/reports/` |

### M1 follow-ups (not blocking; logged from reviews)

| Item | Source |
|---|---|
| A cheaper batch-invariant layout for adapter rows, kept only if A4 still passes (per-row terms cost about 25% decode with four rows on one adapter) | Design 0004 amendment 3 |
| A test that a request ending while its adapter load is in flight leaves no pin; idle-call cancel routing covered by N39d | F14 review round 2, dropped by the approver |
| A test for at most one adapter load per forward boundary; N40a checks the adapter request succeeded | F14 review round 3 |
| `attach` pins the new trainer adapter before releasing the old one, so a load in that window can see five pinned adapters | F14 review round 3 |
| Errors outside `adapterFile` on `importFile` with an unreadable source, and on acquire of a non-safetensors file with a matching hash | F13 review round 2 |
| The engine branch with no plan assignments neither forwards nor goes idle, so a pending load waits for the next forward or idle call | F14 review round 3 |
| Request events lack `engine_first_token_offset_ns` (design 0004 section 8.2); `EngineScheduler.usage(of:)` is internal | F16 review round 1 |
| `gate_skip` events carry skip counters, not the gate's own readings (section 8.2); the 500 ms samples hold pressure, free memory and swap-outs | F16 review round 1 |


## M2, the hub

Started 2026-10-29 on the approver's word. Scope and exit per spec 0001
section 6: jobs, store, routing, CLI and checkpoint resume; A7 to A10 pass.
Tracks after wave 13 are set by design 0005 and may change with it.

### Wave 13: scouts and design

| Step | Track | Scope | Writes |
|---|---|---|---|
| 13a, done | S4, S5, S6 | Read-only scouts: S4 the node's surfaces for M2 (store, HTTP, scheduler, cancel); S5 trainer state a checkpoint must hold and whether optimizer state serializes; S6 repo conventions for a Go module, the Banking77 data and prompt path end to end, and the A1 grading prompt against the HTTP chat path | Reports in `docs/reports/`, written by the orchestrator |
| 13b, done | C3 | Design 0005: hub API, job states, store, routing, node and hub protocol, checkpoint format, job folder lifecycle, CLI, A7 and A8 measurement | New `docs/design/0005-*.md` |
| 13c, done | | Spec 0001 amendment for A7 measured inside the A8 run, if the approver accepts it with design 0005 | `docs/specs/0001-uli-v1.md` |
| 13d, done | | Approver reads design 0005 | |

### Wave 14: seam and failing tests

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 14a, done | C4 | Section 8 as compiling stubs; the wire fixtures; the new test target | `hub/go.mod`, `hub/wire/wire.go`, `hub/jobs/jobs.go`, `hub/store/store.go`, `hub/routing/routing.go`, `hub/api/api.go`, `hub/cli/cli.go`, `hub/cmd/uli/main.go`, `hub/testdata/wire/*.json`, `node/Sources/ULINode/Contract.swift`, `node/Sources/ULINode/Trainer.swift` (declarations only), `node/Sources/ULINode/EngineScheduler.swift` (declarations only), new `node/Sources/ULINode/Checkpoint.swift`, new `node/Sources/ULINode/Hub/*.swift`, `node/Package.swift` |
| 14b, done | T10 | HJ, HS, HP tests and the Go tripwire | `hub/jobs/*_test.go`, `hub/store/*_test.go`, `hub/api/api_test.go`, `hub/api/protocol_test.go`, `hub/wire/*_test.go`, `scripts/test-hub.sh` |
| 14b, done | T11 | A9: HR1 to HR18 | `hub/routing/*_test.go`, `hub/api/a9_test.go` |
| 14b, done | T12 | HC tests and goldens, DC tests | `hub/cli/*_test.go`, `hub/cli/testdata/**`, `hub/cmd/uli/*_test.go`, `demo/banking77/test_to_chat.py` |
| 14b, done | T13 | NC1 to NC9 | New `node/Tests/ULINodeTests/CheckpointTests.swift`, `RunOnIdleTests.swift` |
| 14b, done | T14 | NL1 to NL8, NH1 to NH6 | `node/Tests/ULINodeHubTests/**` |

Every 14b test fails on `unimplemented`, never on a compile error.

### Wave 15: implementation

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 15a, done | F23 | Hub core: jobs, store, API, proxy, key; T10 green | `hub/jobs/*.go`, `hub/store/*.go`, `hub/api/*.go`, `hub/wire/*.go` (not tests), new `docs/reference/hub-api.md`, `docs/reference/README.md` |
| 15a, done | F18 | `NextJob`, `Route`, `Live`; T11 green with F23 | `hub/routing/*.go` (not tests) |
| 15a, done | F19 | Checkpoint, restore, `runOnIdle`, `queueDepth`, `jobEnd`; T13 green | `node/Sources/ULINode/Trainer.swift`, `Checkpoint.swift`, `EngineScheduler.swift`, `docs/architecture/trainer.md`, `docs/architecture/scheduler.md` |
| 15a, done | F21 | The CLI; T12's HC tests green | `hub/cli/*.go`, `hub/cmd/uli/*.go` (not tests), new `docs/developer/hub-and-cli.md`, `docs/developer/README.md` |
| 15b, done | F20 | `ChatTraining`, `HubClient`, `JobRunner`, `RequestMeter`, `uli-node` flags, wiring and fetch; T14 green; needs F19 | `node/Sources/ULINode/Hub/*.swift`, `node/Sources/uli-node/**`, `docs/reference/node-api.md`, `docs/developer/run-node.md`, `docs/architecture/overview.md` |
| 15b, done | F22 | `to_chat.py`, `demo/e2e.sh` with `--smoke`, the evidence bundle; DC tests green | `demo/banking77/to_chat.py`, `demo/banking77/README.md`, new `demo/e2e.sh`, new `changelog.d/m2-hub.md` |

### Wave 16: review, measurement, close

Constraint during any measurement run: no builds or test runs on the machine.

| Step | Track | Scope | Writes |
|---|---|---|---|
| 16a, done | R4 | Independent read-only review of waves 14 and 15 against spec 0001 (G9 to G13, sections 3, 4.5, 4.6, 4.7) and this design, in scope per the review gate | Findings to the orchestrator; fixes go to a new F track with a regression test |
| 16b, done | | `scripts/test-node.sh` and `scripts/test-hub.sh`, full | Run logs with SHA in the journal |
| 16c, done | | `demo/e2e.sh --smoke` (7.1) | Evidence bundle; the overnight run waits for it to pass |
| 16d, done | | `demo/e2e.sh` overnight (7.2) | Evidence bundle and report |
| 16e, done | | M2 close against spec 0001 section 6 | `docs/reports/` |

16d ran two resumes: the gate stalled under memory pressure and the operator
restarted the node. The approver closed A7 on spec 0001's criterion
([M2 close](reports/2026-10-30-m2-close.md)).

### M2 follow-ups (not blocking; logged from the run and reviews)

| Item | Source |
|---|---|
| The gate refuses training at any pressure other than normal, and a paused node never leaves macOS's warning state on its own; it held a job for about 55 min with 44% of memory available. The node does not log which check refuses | Overnight run, M2 close |
| The job record showed `epoch`, `percent` and `elapsedSeconds` as 0 at every mid-run check; the final record has them | Overnight run |
| A job id of `..` would make the runner delete the node's jobs root | R4 |
| A NaN loss can hang the heartbeat | R4 |
| The job runner logs nothing; a failed prepare is not retried | R4 |
| Heartbeats can pause during job work | R4 |
| `jobEnds` keeps detached trainers and their AdamW state for the life of the process | R4 |
| The default node id calls `ProcessInfo.hostName`, which can block on DNS, even without `--hub` | R4 |
| Concurrent checkpoint PUTs for one job on the hub | R4 |
| The hub holds the `resuming` mark in memory only | R4 |
| A late overlapping adapter PUT with different bytes overwrites the adapter and its `adapter.json`; the node retries with the same file, so the design's flow does not produce it | R4a round 3 |
| `uli eval` aborts the whole run on one failed request; `uli watch` exits on a transient hub error | R4 |
| `uli hub` handles SIGINT only | R4 |

## M3: uli inside the Darkbloom provider (design 0006)

[Design 0006](design/0006-m3-darkbloom-provider-patch.md) approved 2026-10-31. Wave 0 for M3 is the [scout report](reports/2026-10-31-m3-scouts-s7-s10.md). Local runs first; M3-A6 runs on a rented cloud Mac afterwards.

### Wave 16: seam contract, patch rebase, gate tests

| Track | Scope | Owned files |
|---|---|---|
| C5 | Seam contract for track D: hook signatures at d-inference `6ffeaf06c`, package graph, adapter attach on the vision path, adapter chat routing, node routes; tracks for waves 17 and 18 | `docs/design/0006-m3-darkbloom-provider-patch.md` section 10, `docs/TASKS.md` M3 section |
| P1 | Patches `0001` and `0002` rebased onto `mlx-swift-lm` `7933a0fa`, `0003` carried over; a provider bootstrap that builds `vendor/d-inference` at `6ffeaf06c`, patched or not; an apply check for both patch sets (M3-A1, apply part) | new `patches/mlx-swift-lm-7933a0fa/**`, new `scripts/bootstrap-provider.sh`, new `scripts/check-patches.sh`, `patches/README.md`, `docs/developer/build.md` |
| T15 | M3-G1 as failing tests: the gate on warning pressure with ample and with low available memory, on critical pressure, and the logged reason and inputs | `node/Tests/ULINodeTests/TrainingGateTests.swift` |

### Wave 17: seam stubs, gate fix, failing tests

Starts once P1 and T15 have merged. 17a runs first, its two tracks in parallel in worktrees under `~/Desktop/code/uli-wt/`. The 17b tracks run in parallel after C6. Each 17b test fails on `unimplemented` or on a missing call site, never on a compile error. Design 0006 section 10 is the contract for every track below.

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 17a | C6 | Section 10 as compiling stubs. The hosted `EngineScheduler` members and `HostedNode` throw `ULIError.unimplemented` or return refusing values. Patch `0001` carries `ULIResearch`, the host protocol, its types and the new parameters, with no call sites. Patch `0002` carries the package graph and a stub `ULIResearchHost` target. The Darkbloom `LICENSE` goes beside the first patch. Gate: `scripts/test-node.sh` passes unchanged, and the patched provider builds | `node/Package.swift`, `node/Sources/ULINode/EngineScheduler.swift` (declarations only), new `node/Sources/ULINode/Hub/HostedNode.swift`, new `patches/d-inference/0001-uli-research-hooks.patch`, new `patches/d-inference/0002-uli-research-host.patch`, new `patches/d-inference/LICENSE`, `scripts/bootstrap-provider.sh` (patch list and exports only) |
| 17a | F28 | The gate fix of section 5.4 (D4); T15's M3-G1 tests green | `node/Sources/ULINode/TrainingGate.swift`, `docs/architecture/scheduler.md` (gate section only) |
| 17b | T16 | HS1 to HS10 (section 10.9.1) | new `node/Tests/ULINodeTests/HostedSchedulerTests.swift`, new `node/Tests/ULINodeTests/HostedTinySupport.swift` |
| 17b | T17 | HN1 to HN6 (section 10.9.2) | new `node/Tests/ULINodeHubTests/HostedNodeTests.swift` |
| 17b | T18 | R1 to R11 and L1 (section 10.9.3), with the `ULIResearchTests` target and the tiny Qwen3.5 fixture | new `patches/d-inference/0003-uli-research-tests.patch` |
| 17b | T19 | M3-A1, both forms of M3-A2, L2 and P1 (section 10.9.4), with offline unit tests of their comparisons | new `scripts/m3/**` |

Track E (`demo/m3-provider.sh`, M3-A3 to M3-A7) is not in wave 17: it waits for the procedure of design 0006 section 10.12, question 7.

### Wave 18: implementation

Ordered by dependency: 18a in parallel, then 18b, then 18c, then the 18d runs. Implementers change bodies, never the signatures C6 wrote.

| Step | Track | Scope | Owned files |
|---|---|---|---|
| 18a | F29 | `EngineScheduler`'s hosted mode (section 10.8); HS1 to HS10 green, and every existing node suite still green | `node/Sources/ULINode/EngineScheduler.swift`, `docs/architecture/scheduler.md` |
| 18a | F30 | Patch `0001`'s call sites and registry (section 10.4); R1 to R10 green against the fake host | `patches/d-inference/0001-uli-research-hooks.patch` |
| 18b | F31 | `HostedNode`; HN1 to HN6 green; needs F29 | `node/Sources/ULINode/Hub/HostedNode.swift`, new `docs/reference/provider-host.md`, `docs/reference/README.md` |
| 18c | F32 | `ULIProviderHost` and its registration in `runLocalStandalone` (patch `0002`); R11 and L1 green; needs F30 and F31 | `patches/d-inference/0002-uli-research-host.patch`, `patches/README.md`, new `docs/developer/run-provider.md`, `docs/developer/README.md` |
| 18d | | M3-A1 with both builds; then on the development Mac M3-A2 in its 16 GB form, L2 and P1, with no builds or test runs during them | Run logs with SHA in the journal |

### Wave 20: Track E, the cloud run

Design 0006 section 10.13, approved 2026-10-31. T21 lands failing tests first, then E1 makes them pass.

| Track | Scope | Owned files |
|---|---|---|
| T21 | Offline unit tests of the M3-A3, M3-A4, M3-A5 and M3-A7 pass rules: TTFT parsing from SSE and the p99 difference, the job-record checks, the accuracy band, the log scans | new `scripts/m3/test_e2e_checks.py`, new fixtures under `scripts/m3/fixtures/e2e/` |
| E1 | `demo/m3-provider.sh` (section 10.13 steps 1 to 6) and `scripts/m3/check_e2e.py` with the pass rules; T21 green, `scripts/m3/test-m3.sh` still green | new `demo/m3-provider.sh`, new `scripts/m3/check_e2e.py`, new `scripts/m3/ttft.py`, `scripts/m3/test-m3.sh` (test discovery only) |

### Wave 21: thinking off for adapter requests

Design 0006 section 10.6 rule 9 and test R13, approved 2026-10-31. Requests without `enable_thinking` false reached an adapter with thinking on, a prompt the adapter never trained on.

| Track | Scope | Owned files |
|---|---|---|
| T22 | R13, failing: an admitted request renders with thinking off under every thinking control; a base request keeps the provider's rules | `patches/d-inference/0003-uli-research-tests.patch` |
| F34 | The rule, first in `templateAdditionalContext`, keyed on `controls.uliAdmission`; R13 green, R1 to R12 and L1 still green | `patches/d-inference/0001-uli-research-hooks.patch` |

### Wave 19: review R5 and its fix

Review R5 (`claude-opus-5-5`) found one in-scope finding: a slot that fails after `slotDidBuild` left the host attached to a dead engine (design 0006 amendment R5-1).

| Track | Scope | Owned files |
|---|---|---|
| T20 | R12, failing: an abandoned slot retires the host's node and the next build re-attaches | `patches/d-inference/0003-uli-research-tests.patch` |
| F33 | `slotDidRetire` on every throw or unwind after `slotDidBuild`; R12 green, R1 to R11 and L1 still green | `patches/d-inference/0001-uli-research-hooks.patch` |

Out of scope, follow-ups from R5: the hosted `stop()` race in `EngineScheduler` (not reachable through the current host); admit waiters are not strictly oldest first; `slotWillBuild` hashes weights before the model-type check; `compare_a1` accepts any passing `ULIResearchTests` case; `HostedNode.unbind` meters base and refused requests; adapter-only traffic does not reload a retired slot (section 10.12, question 5).

### Wave 22: Phase 0, the agent interface and the job id guard

[Design 0007](design/0007-agent-interface-and-job-id-guard.md), approved 2026-11-02. T23 and T24 land failing tests first; F35 and F36 make them pass; K3 writes the docs; then review and L1.

| Track | Scope | Owned files |
|---|---|---|
| T23 | Failing tests MC1 to MC8; adds the SDK pin the tests import | new `hub/cli/mcp_test.go`, new `hub/cli/testdata/mcp/`, `hub/go.mod`, new `hub/go.sum` |
| T24 | Failing tests JG1 to JG3, WP1 | new `node/Tests/ULINodeHubTests/JobIDGuardTests.swift`, `hub/store/store_test.go`, new `hub/api/progress_test.go` |
| F35 | `uli mcp`, the D5 refactor, the skill | new `hub/cli/mcp.go`, `hub/cli/commands.go`, `hub/cli/cli.go`, new `skills/uli/SKILL.md` |
| F36 | The id guard on hub and node | `node/Sources/ULINode/Hub/JobRunner.swift`, `hub/store/store.go` |
| K3 | Docs | new `docs/reference/mcp.md`, `docs/developer/hub-and-cli.md`, `docs/reference/hub-api.md`, `docs/reference/README.md` (the design index already lists 0007) |

Review R8 of F36 found one in-scope gap: JG2 still passes when `removeDirectChild` deletes without its direct-child check (D6). T26 lands the failing test first, then F37 makes it pass; review R8 round 2 follows. Review R9 checks K3 against the code.

| Track | Scope | Owned files |
|---|---|---|
| T26 | `JG2_removeDirectChildDeletesOnlyDirectChildren`, failing: calls the delete check directly with the jobs folder, `jobs/..`, `jobs/j-99999999/..`, `jobs/a/b`, `jobs/../x` (all survive) and `jobs/j-0123abcd` (removed) | `node/Tests/ULINodeHubTests/JobIDGuardTests.swift` |
| F37 | `JobRunner.removeDirectChild(_:in:)` as an internal static seam with the same body; the instance call sites use it; T26 green | `node/Sources/ULINode/Hub/JobRunner.swift` |

Out of scope, follow-ups from R7 and R8. `TestMC2Stdout` tests `mcpEnv` alone, so reverting its call in `runMCP` fails no test. `uli_eval` names only the first hub code when rows fail with different codes. `mcpEnv` would set `Stdout` to nil if `Stderr` were nil. The comment in `prepare()` names an id re-check that `end()` does not do. `prepare()` checks the id twice. A skipped `job.json` stays on disk. A refused assignment still passes `jobs/.upload-<id>.safetensors` to the delete check and drops the in-memory bank entry for its name.

Out of scope, follow-ups from R9. The `uli` usage text says every command except `hub` takes `--hub`, but `mcp` takes no flags. The changelog fragment leaves out "lowercase" from the id rule. The Claude Code block in `docs/reference/mcp.md` adds `uli` twice and does not mention `-s user`. That page's client configuration section is how-to steps on a reference page. Some table ledes run to several sentences. The Hermes Agent block has no source in the tree and is marked `[INFERENCE]`. The first hub build downloads the SDK and 8 indirect modules. The page does not say `uli_eval` writes its answers file under `$TMPDIR`. Design 0007's status line still reads Approved. The doc comment on `NewMCPServer` says every tool call builds a client, but `uli_check_dataset` builds none. `docs/reference/mcp.md` does not say a `tools/call` with no `params` gets JSON-RPC -32600, or that `MCPGODEBUG` and protocol version 2026-07-28 change some codes.

Out of scope, follow-ups from R8 round 2. No test fails if `end()` or the upload cleanup deletes without calling `removeDirectChild`. The last-component checks in `removeDirectChild` are never exercised and are probably unreachable after standardizing.

Follow-ups from L1. The skill's base-eval step gives the base no label list, so the base scores 0 where A8 scored 69 of 100. Each 60-second wait in a headless session ends a turn, so an agent polling for 35 minutes cost USD 2.00.


### Wave 23: private alpha readiness

[Design 0008](design/0008-private-alpha-readiness.md), approved 2026-11-02. Its section 6 is the track table: T25 and T26b write failing tests, then F38 and F40, then F39, then K4, then one review. Each step is committed when it ends.

| Track | State |
|---|---|
| T25, T26b | Done: `2e737bf`, `ae0f4b2` |
| F40 | Done: `805bf98` |
| F38, F39 | Done: `1e7322d`, `85680ae`; TK4 test fixed in `2b7db1e` |
| K4 | Done: `ba18653`, `a971ce7` |
| Review R10 | Round 1: three in-scope findings, fixed in `56fa372` and `dec7e29`. Round 2: none; loop closed |

Out of scope, follow-ups from R10. TK5's adapter download case asks for an adapter by job id, so it passes without the tester check. No test chats with another tester's adapter while its job is training. `GET /v1/nodes` gives testers the node's URL; nodes bind to 127.0.0.1 by default. `health.sh` reports a 401 as "hub unreachable". `Server.dir` is derived from `st.DatasetPath`; a store accessor would be cleaner. The usage text omits `tester` from the commands that take no `--hub`.

### Wave 24: alpha usage metrics

[Design 0009](design/0009-alpha-usage-metrics.md), approved 2026-11-02, with tokens trained added at approval. Its section 6 is the track table.

| Track | State |
|---|---|
| T27, T28, T29 | Done: `b5e256f`, `fab5832`, `8e81049` |
| F41, F42, F43, F44 | Done: `cd4dc59`, `a5045bf`, `8f6ec49`, `05ae929` |
| K5 | Done: `4da7523` |
| Review R11 | Round 1: F1 and F2 fixed in `ba614ca`, `bd80416`. Round 2: none; loop closed |

Out of scope, follow-ups from R11. A chat refused for want of a node (503) carries no `node_kind` and is counted as `uli-node`; it never counts toward `darkbloom-provider`. Chats refused before routing (400, 404) write no event, so they are missing from failed requests. Job events are written while the hub's lock is held, so a slow disk would delay other routes.

### Wave 25: audit R12 of waves 23 and 24

A full audit of `44fa488..d0868ad` and uli-web `2d001f1`: four fresh Opus reviewers by area, an Opus verifier or an orchestrator mutation rerun per finding, and mutation passes on the tester checks and the metrics. [Design 0009](design/0009-alpha-usage-metrics.md) section 7 holds the amendment.

| Track | Scope | Owned files |
|---|---|---|
| T30 | Failing tests: TK5's adapter download by a succeeded job's name, TK12 (a tester chatting with an operator adapter and with another owner's training adapter), MX15 to MX19 | `hub/api/testers_test.go`, `hub/api/metrics_test.go`, `hub/cli/stats_test.go`, `hub/cli/testdata/metrics/` |
| T31 | Failing script tests: install's default `~/.local/bin`, the arm64 build, no temporary file left on a mismatch, the webhook text holds the reason, a 401 is reported as a rejected key, a missing `go` fails the build check | `scripts/release/test_release.sh`, `scripts/alpha/test_health.sh` |
| F45 | D9 to D12 in the hub and `uli stats` | `hub/api/nodes.go`, `hub/api/metrics.go`, `hub/api/jobs.go`, `hub/jobs/jobs.go`, `hub/cli/stats.go` |
| F46 | `health.sh` names a rejected key | `scripts/alpha/health.sh` |
| T32 | Failing node tests: a checkpoint written after a resume holds the carried total (C1), a checkpoint without `tokens` reads as 0 (C2), the adapter upload sends `Uli-Tokens` (C3) | `node/Tests/ULINodeHubTests/TrainingTokensTests.swift`, `node/Tests/ULINodeHubTests/HubClientTests.swift`, `node/Tests/ULINodeTests/CheckpointTests.swift` (additions only) |
| T33 | Failing test MX20 (review round 2) | `hub/cli/stats_test.go`, new `hub/cli/testdata/metrics-badline/` |
| F47 | MX20: an unreadable line outside the range warns | `hub/cli/stats.go` |
| T34 | Failing test: a line over the scanner limit outside the range warns instead of failing (review round 3) | `hub/cli/stats_test.go` |
| F48 | Over-long lines outside the range are skipped like other unreadable lines; inside, the error names the file | `hub/cli/stats.go` |
| T35 | Test: the good lines before and after an over-long line outside the range still give their jobs' starts (review round 4, R4-1) | `hub/cli/stats_test.go` |
| K6 | Docs: the terms and the site say the dataset's system message stays with the adapter; quickstart troubleshooting by the CLI's messages; `uli stats` takes no `--hub` or key; the `chat` event's trigger | `docs/tester/terms.md`, `docs/tester/quickstart.md`, `docs/developer/hub-and-cli.md`, `docs/reference/hub-api.md`, uli-web `data/index.html` |

Order: T30 and T31, then F45 and F46, then K6, then review R12 round 2.

| Track | State |
|---|---|
| T30, T31 | Done: `61c3634`, `9e32953` |
| F45, F46 | Done: `fad6972`, `d174890` |
| K6 | Done: `cd5b45f`, `5710361`, `d5d7518`; uli-web `f1a2bdb`, `dcb6ff5` |
| T32 | Done: `0cedef2` |
| T33, F47 | Done: `045c1cf`, `b064537` |
| T34, F48 | Done: `1dc9c00`, `8a97cea` |
| T35 | Done: `bb04299` |
| Review R12 | Round 1: four area reviewers, 23 in-scope findings. Round 2: four (a regression in `uli stats`, D9's scope, two doc sentences). Round 3: one (an over-long line outside the range). Round 4: none in scope by its own gate; its R4-1 test gap was promoted and fixed in T35, checked by mutation. Loop closed |

Out of scope, follow-ups from R12. `GET /v1/nodes` gives testers the node's URL. A wrong method on a node route answers 405 before the tester check. Two concurrent `uli tester` processes can lose a write. `hub-api.md` says a tester's job is removed from node listings; it is `"job": null`. `uli help` omits `tester` and `stats` from the commands without `--hub`. `build.sh` has no `-trimpath`; `health.sh` and `install.sh` put the key and webhook URL in curl's argv; the script tests run from no Makefile target; `health.sh` exits 127 without python3. The usage changelog says tokens are exact; a stream without `include_usage` gives `null`. A partial metrics write followed by a later append joins two lines; a store error after a state change can lose or repeat a job event, and `uli stats` does not de-duplicate. `ttfb_ms` is taken when the response headers arrive. The hub accepts negative `tokens` in reports and any `kind`. A cancel snapshots the node's counters before detaching. `nodeKind` appears in the job API and is not in the field tables. Stats tests: no case where start and end kinds differ; the MX20 inside case checks "2" rather than "line 2"; the 4 MiB limit is not tested at its boundary and is one byte larger for a last line without a newline.
