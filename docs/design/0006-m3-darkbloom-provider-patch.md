# Design 0006: M3, uli inside the Darkbloom provider

> Last updated: 2026-10-31

Status: Approved by the approver, 2026-10-31, with D1 to D4 as recommended. D5: the approver rents a cloud Mac at or above 24 GB for M3-A6 once the local tests pass.

M3 meets [spec 0001](../specs/0001-uli-v1.md) goal G14: a research-only patch to the Darkbloom provider that exposes its training gaps and runs one uli job in local direct mode on a Mac that meets the model's memory floor. Until now uli has trained inside its own node, which drives Darkbloom's open engine. M3 moves the same training into Darkbloom's own provider process, the program real providers run.

Evidence read for it: the [M3 scout report](../reports/2026-10-31-m3-scouts-s7-s10.md) (S7 to S10), [design 0004](0004-m1-adapter-serving-on-enginev2.md), [design 0005](0005-m2-hub-jobs-and-resume.md), the [M2 close](../reports/2026-10-30-m2-close.md), and the d-inference `LICENSE`. Citations into d-inference name the snapshot (PIN `bab16fe8a` or HEAD `6ffeaf06c`) and a path under `provider-swift/Sources/`.

## 1. Objective

One uli job trains to completion inside a patched `darkbloom start --local` provider serving Qwen3.5-9B, in the engine's idle calls, while the provider keeps serving requests. The finished adapter is served by the same provider and answers the 100 held-out Banking77 rows as well as M2's did.

## 2. Non-goals

- Fleet mode. No coordinator, no attestation, no routing of real Darkbloom traffic. A patched build has a different binary hash and cannot attest (S9).
- Privacy layer 2. Datasets and adapters get uli v1's handling (spec 0001, section 4.6), not prompt-grade encryption. Section 8 maps the gap; closing it is a later milestone.
- Shipping to providers or opening an upstream pull request inside M3. The patch is offered upstream after M3 closes, on Darkbloom's terms.
- Other models, the cluster runtime, and multi-node work.
- Any d-inference code inside uli's directories (spec 0001, section 4.7).

## 3. Decisions for approval

| # | Question | Options | Recommendation | Why |
|---|---|---|---|---|
| D1 | Which d-inference to patch | PIN `bab16fe8a` (engine `aee6ebb6`, uli's measured base) or HEAD `6ffeaf06c` (engine `7933a0fa`) | HEAD, frozen at one commit for the whole milestone | The patch is offered upstream, and HEAD is what Darkbloom runs. On `7933a0fa`, `0003` applies cleanly and `0001` and `0002` each fail at one spot where upstream added an argument (S10). The uli node stays on `aee6ebb6` |
| D2 | How a job enters the provider | (a) a CLI flag naming a job folder; (b) the node job protocol of design 0005 on the provider's local HTTP server | (b) | The uli hub and CLI then drive a Darkbloom provider exactly as they drive a uli node, so `uli submit`, `watch` and `eval` work unchanged and M2's end-to-end script becomes M3's test |
| D3 | The 16 GB development Mac | Develop on 16 GB with a research-only switch that zeroes the load gate's headroom term; or develop only on 24 GB | 16 GB with the switch, exit run on 24 GB | No flag bypasses the gate today, and its formula refuses 16 GiB even when idle (S8). The switch is off by default and named for research. The exit test (M3-A6) runs with it off |
| D4 | The memory-pressure gate stall (M2's first follow-up) | Fix it in M3, or leave it to Phase 0 | Fix it in M3, as track G | Every M3 run is long and unattended. The stall held training off for about 55 minutes in M2 and never cleared on its own |
| D5 | The 24 GB Mac | Owned, borrowed, rented by the hour, or Darkbloom's test hardware | Decided: a rented cloud Mac, after the local tests pass | Without one, M3-A6 cannot run and M3 cannot close |

## 4. What the provider looks like (S7, S8)

- `darkbloom start --local --model <id>` runs a coordinator-less provider with an OpenAI-style HTTP API, through `StandaloneServer` (PIN `ProviderCore/Server/StandaloneServer.swift:145`). The code admits `qwen3_5` there although the doc names only gpt-oss and gemma-4.
- The engine is built in `EngineV2Factory+Production.swift` (PIN `:361`) with no loop observer. Both the engine and the model container are internal to `ProviderCore`.
- uli's artifact advertises vision, so the provider loads it on the vision path, where the engine runs a separate text target over the same weight arrays (PIN `EngineV2SlotFactory+MTP.swift:93-109`). Adapters must attach to that text target.
- The engine watchdog flags any step over 30 s, idle work included. uli's longest piece had p99 0.145 s in M1.
- The provider already watches memory pressure and the last inference time, and does not read swap.

## 5. Design

### 5.1 Patches

| Patch set | Base | Content |
|---|---|---|
| `patches/mlx-swift-lm/` at `7933a0fa` | Layr-Labs/mlx-swift-lm | `0001` and `0002` rebased onto the new argument lists; `0003` unchanged. The `aee6ebb6` set stays for the uli node |
| `patches/d-inference/` at `6ffeaf06c` | Layr-Labs/d-inference | `0001-uli-research-hooks`: an optional loop-observer parameter through the production engine factory; an accessor that hands the engine's text-target model and the engine to a registered training host; the research headroom switch (D3). `0002-uli-job-routes`: the design 0005 node routes on the local server, compiled only when the research flag is set |

The Darkbloom `LICENSE` is copied beside the first d-inference patch. The patches change nothing when the research flag is off; M3-A1 tests that.

### 5.2 Where uli's code runs

uli's training code (`ULINode`: scheduler, gate, trainer, adapter bank, job runner) is MIT and is added to the patched provider as a Swift package dependency by local path. The glue that adapts provider types to uli's protocols lives in d-inference patch `0002`, because it names provider types. No d-inference source enters uli's directories.

The glue registers a training host when the provider loads Qwen3.5-9B. The host installs uli's observer on the engine, attaches the adapter bank to the text target's linear layers, and serves the node routes. The scheduler, gate and trainer are the ones M1 and M2 measured.

### 5.3 Memory

The provider's MLX limit on 16 GiB is 10 GiB. The training gate keeps uli's 1.5 GB MLX headroom check and reads the provider's own limit. With D3's switch on, the load gate needs about 10.8 GiB available; the KV guard may still unload the model under load, and M3-A3 records any unload.

### 5.4 The gate fix (D4)

Pause on critical pressure; on warning, pause only while available memory is under a threshold set from M2's numbers (44% available at the stall). Log the refusing reason on every pause, with the gate's inputs. The fix lands in uli's `TrainingGate`, so the uli node gets it too.

The contract tests T15 target:

- `TrainingGate.Reading` gains `availableBytes: Int?` (memory the system can hand out without swapping: free, inactive, speculative and purgeable pages) and `physicalBytes: Int`.
- `TrainingGate.init` gains `minAvailableFractionOnWarning: Double = 0.20` and `log: @escaping @Sendable (String) -> Void`. `live()` passes a logger that writes to standard error.
- `Reason` replaces `pressure` with `criticalPressure` and `warningLowAvailable`. Pressure level 1 is normal, 2 warning, 4 critical, as `SystemProbe.memoryPressure()` reports.
- Normal pressure trains. Warning trains while `availableBytes` is at least the fraction of `physicalBytes`, and refuses with `warningLowAvailable` below it. Critical refuses with `criticalPressure`. A warning reading with `availableBytes` nil refuses with `unreadable`. The headroom, free-memory and swap checks keep their order and meaning.
- `check()` logs one line when the gate starts refusing or the reason changes, naming the reason and every input of the reading, and one line when it allows training again. Repeated identical refusals log nothing more.

## 6. Acceptance tests

| Test | Pass when |
|---|---|
| M3-A1 | All patches apply in order to their pinned bases with `git apply --check`; the patched provider builds; `make provider-test` matches the unpatched baseline's counts with 0 skipped, research flag off |
| M3-A2 | With the research flag on and no job, 20 fixed prompts at temperature 0 return the same tokens as the unpatched provider |
| M3-A3 | `uli submit` through the hub to the patched local provider trains the Banking77 job of M2 to completion with no manual step, and the provider logs no engine-unhealthy mark |
| M3-A4 | During M3-A3, at 0.2 requests per second through the provider's own API, training adds at most 0.25 s p99 to time to first token against a paired no-training run |
| M3-A5 | The provider serves the finished adapter by name; on the same 100 held-out rows it scores within 3 points of M2's 90, and base requests in the same batch match M3-A2 |
| M3-A6 | M3-A3 to M3-A5 pass on a Mac at or above the catalog's 24 GB floor with the research headroom switch off |
| M3-A7 | The job's dataset folder is gone when the job ends, as in A10 |
| M3-G1 | Gate unit tests: warning with ample memory trains; warning with low memory pauses; critical pauses; every pause logs its reason and inputs |

Runs on 16 GB with the switch on are reported as development runs and never as the exit.

## 7. Pre-mortem

It is M3's close date and M3 did not close. The likely reasons, most likely first:

1. No 24 GB Mac. Mitigation: D5 is decided: a rented cloud Mac.
2. Adapters attach to the wrong model on the vision path and training does nothing to served answers. Mitigation: the first test of track D asserts that a nonzero adapter changes the engine's logits.
3. Upstream moves again and the patch rebases twice. Mitigation: D1 freezes one HEAD commit; rebase once, at the upstream offer.
4. The provider's KV guard unloads the model mid-job. Mitigation: M3-A3 logs unloads, and the job resumes from its checkpoint per design 0005.
5. The provider's test suite is slow or flaky on this Mac. Mitigation: record the unpatched baseline first, in wave 1.
6. Darkbloom declines the integration. M3 still produces research evidence and a paper section; roadmap checkpoint "Darkbloom declines" applies.

## 8. Mapping uli's data onto Darkbloom's privacy model

Spec 0001, section 4.6 makes this M3 work.

| Darkbloom protects a prompt with | A uli dataset or adapter in M3 |
|---|---|
| NaCl box to a per-process key, bound to a Secure Enclave attestation | Not used. Direct mode is plain HTTP with a token for prompts too (S9) |
| Plaintext only inside the hardened provider process | The dataset is written to the job folder on disk, as in uli v1 |
| Debugger denial, no core dumps, environment scrub in release builds | Inherited by training in a release build of the patched provider; a debug build has none |
| Darkbloom's stated limits: the provider is the plaintext endpoint; no guaranteed memory wiping | Apply equally to training data |

Two facts shape the later milestone: the provider's key changes on every restart, so a dataset sealed to it would not survive uli's resume; and responses are text streams, so an adapter has no binary return path today.

## 9. Tracks for wave 16

| Track | Owns | Tests first |
|---|---|---|
| P, patches | `patches/mlx-swift-lm/` rebased set; `scripts/bootstrap.sh` support for two bases | M3-A1 apply checks |
| D, provider patch | `patches/d-inference/` | M3-A1 build and suite; M3-A2; the logits test from pre-mortem 2 |
| G, gate | `node/Sources/ULINode/TrainingGate.swift`, its tests | M3-G1 |
| E, end to end | `demo/m3-provider.sh`, the evidence bundle | M3-A3 to M3-A7 |

`scripts/bootstrap.sh` ran again in the main checkout on 2026-10-31; its `vendor/mlx-swift-lm` lacked patch `0003`'s call sites (S7, re-checked) and now has them.

## 10. Seam contract

Written in wave 16 by track C5 before any test or implementation of track D.

This section fixes every interface between uli's node code, the patched provider and the tests, so the tracks of waves 17 and 18 can work in parallel. Track C6 writes the declarations below as compiling stubs; implementers replace bodies, never signatures.

Citations name their commit. HEAD is d-inference `6ffeaf06c`, with paths under `provider-swift/Sources/` as in section 4; paths outside it carry their `provider-swift/` or repository-root prefix. LM is mlx-swift-lm `7933a0fa`, paths under `Libraries/`. MX is mlx-swift. uli paths are at this branch's base, `7fc7feb`. Nothing here copies d-inference text: d-inference symbols are named, and every declaration below is new code.

### 10.1 Decisions in brief

| # | Question | Decision |
|---|---|---|
| S1 | One mlx-swift-lm | The patched provider builds against `vendor/d-inference/libs/mlx-swift-lm` at `7933a0fa` with `patches/mlx-swift-lm-7933a0fa/0001` to `0003` applied, and against `libs/mlx-swift` at the d-inference gitlink. ULINode joins as a path dependency and names those two directories through two environment variables, so SwiftPM sees one location per identity |
| S2 | API drift | ULINode's sources need no change for `7933a0fa`. Every API they call is unchanged or gained only defaulted members. The rebased `0001` and `0002` keep their public declarations |
| S3 | Hooks | Patch `0001` threads an optional loop observer through `assembleProductionBuild` and `makeProductionBuild` into `EngineV2(...)`. It calls a registered host at five points: slot build, engine built, slot retired, engine request id minted, engine request id dropped |
| S4 | Vision path | The engine forwards through the extracted `MLXLLM.Qwen35Model`, a separate instance over the wrapper's weight arrays. uli's adapter bank wraps that instance's layers after extraction and before backend preparation |
| S5 | Adapter chat | `model` is `<base>:<adapter>`. The local chat responder asks the host to admit the adapter, rewrites `model` to the slot id, and carries the admission to the bridge. The bridge binds the minted engine request id before `engine.submit`, and the observer's bracket reads that binding |
| S6 | Routes and port | No new route. The provider serves `POST /v1/chat/completions` on `127.0.0.1:8000` with `--no-auth`, and uli's `JobRunner` runs in process as the hub's client |
| S7 | uli's side | `EngineScheduler` gains a hosted mode over an engine another program builds. A new `HostedNode` bundles base, bank, store, scheduler, gate and job runner for the host. `JobRunner` is unchanged |
| S8 | Research switches | `DARKBLOOM_ULI_RESEARCH=1` turns the host on. `DARKBLOOM_ULI_ZERO_LOAD_HEADROOM=1` zeroes the `--local` load gate's headroom term, on its own. Both are compiled in and inert unless the value is exactly `1` |
| S9 | Where tests live | uli-side tests in `node/Tests/`; provider-side tests in d-inference patch `0003`; black-box checks of the built binary in `scripts/m3/` |

### 10.2 The package graph

Verified facts:

1. A path dependency's identity is the last component of its path, not the manifest's `name`. A probe on Swift 6.3.3 (`swiftlang-6.3.3.1.3`, 2026-10-31) named uli's node package `uli-node` in a product reference, and SwiftPM refused it: the valid packages were `mx`, `lm` and `node`. The provider therefore names the product `.product(name: "ULINode", package: "node")`.
2. When the root and a dependency declare the same identity at two different paths, the root's path wins. The probe's root depended on `libs/lm` and `libs/mx` and on a `node` package that depended on `vendor/lm` and `vendor/mx`. Every module compiled against the root's copies. SwiftPM printed "Conflicting identity ... This will be escalated to an error in future versions of SwiftPM" for both identities. With `vendor/` removed the build still passed, so an overridden path is never loaded.
3. A root path dependency also overrides a dependency's URL dependency of the same identity, and the provider relies on this today. LM `Package.swift:73-75` asks for `https://github.com/Layr-Labs/mlx-swift.git` at `c633d221`; the root declares `../libs/mlx-swift` (HEAD `provider-swift/Package.swift:38`); `provider-swift/Package.resolved` holds no `mlx-swift` pin.
4. Naming the root's exact paths in the dependency removes the conflict. The probe with both variables of the table below set built with no warning; with them unset it fell back to fact 2.
5. Tools versions are node `6.2`, provider `6.1` (`provider-swift/Package.swift:1`) and LM `6.2`. A dependency may declare a newer tools version than its root; LM already does.
6. Shared remote packages resolve to versions all three accept: `swift-transformers` 1.3.3 (node `exact`, provider `from: "1.3.0"`, LM `from: "1.3.2"`, resolved 1.3.3) and `hummingbird` 2.23.0 (node `from`, provider `exact`).

Decision:

| File | Change |
|---|---|
| `node/Package.swift` | Adds `import Foundation`. The mlx-swift-lm dependency becomes `.package(path:)` with `ULI_MLX_SWIFT_LM_PATH` when set and non-empty, else `"../vendor/mlx-swift-lm"`. The mlx-swift dependency becomes `.package(path:)` with `ULI_MLX_SWIFT_PATH` when set and non-empty, else today's URL at `eedca444`. With both unset the node builds exactly as today |
| `provider-swift/Package.swift`, patch `0002` | Dependency `.package(path: "../../../node")`, which is uli's `node/` seen from `vendor/d-inference/provider-swift`. New target `ULIResearchHost` at `Sources/ULIResearchHost`, depending on `ProviderCore`, `.product(name: "ULINode", package: "node")`, `MLXLLM` and `MLXLMCommon`. The `darkbloom` executable target adds `ULIResearchHost`. `ProviderCore` does not depend on ULINode |
| `provider-swift/Package.swift`, patch `0003` | Test target `ULIResearchTests` at `Tests/ULIResearchTests`, depending on `ProviderCore`, `ULIResearchHost`, the `ULINode` product, `MLX`, `MLXNN`, `MLXLLM`, `MLXVLM`, `MLXLMCommon`, `MLXLMServer`, `Hummingbird` and `HummingbirdTesting` |
| `provider-swift/Package.resolved` | Regenerated by the first resolve. Every pin stays byte-identical; only `originHash` may change. A changed pin fails M3-A1 |
| `scripts/bootstrap-provider.sh` | For the patched tree it applies `patches/mlx-swift-lm-7933a0fa/*.patch` in order to `vendor/d-inference/libs/mlx-swift-lm`, then `patches/d-inference/*.patch` in order to `vendor/d-inference`. It exports `ULI_MLX_SWIFT_LM_PATH` and `ULI_MLX_SWIFT_PATH` as the absolute paths of `vendor/d-inference/libs/mlx-swift-lm` and `vendor/d-inference/libs/mlx-swift` for every `swift` and `make` call it runs |

Result: in the patched provider, ULINode, the provider and LM compile against one mlx-swift-lm checkout and one mlx-swift checkout, both the provider's. The uli node keeps `vendor/mlx-swift-lm` at `aee6ebb6` and mlx-swift at `eedca444`. The provider stays the root because its manifest owns the release switches (`provider-swift/Package.swift:10-19`) and its suite is M3-A1's baseline.

### 10.3 ULINode against mlx-swift-lm 7933a0fa

Method: each symbol ULINode or `uli-node` takes from mlx-swift-lm was located in its defining file, and that file diffed with `git diff aee6ebb6 7933a0fa`; mlx-swift's `Source/MLX`, `Source/MLXNN` and `Source/MLXOptimizers` were diffed `eedca444..c633d221`. This is a static check. The C6 gate in wave 17 is the build.

| API | Used by | Change between the pins | Required change |
|---|---|---|---|
| `EngineV2.init`, `submit`, `cancel`, `shutdown`, `capacity`, `packedPrefillActivity`, `mtpMetricsSnapshot` | `EngineScheduler` | No signature changed; `EngineV2.validateRequest` now refuses cluster media. The last init parameter is still `miMoPrefillMemoryBudget` (LM `MLXLMCommon/ContinuousBatchingV2/EngineV2.swift:295`), after which `0003` appends `loopObserver` | None |
| `CBv2Request.init` | `EngineScheduler.handOver` | Gains a last parameter `stopStringScope` with a default | None |
| `CBv2SchedulerConfig` | `EngineScheduler.init` | Gains `demandedLatestCheckpointMinimumTokens`, default `nil` | None |
| `CBv2TextDetokenizerFactory` | `EngineScheduler.init` | Gains an overload `makeDetokenizer(stopStrings:scope:)` | None |
| `CBv2ContiguousKVBackend`, `CBv2LayerCacheBank`, `CBv2LayerCache`, `CBv2SteppableLanguageModelAdapter`, `CBv2DefaultSampler`, `CBv2EngineLoopConfig`, `CBv2MTPConfig`, `CBv2Event`, `CBv2Usage`, `CBv2RequestID` | `EngineScheduler` | Additive public members only | None |
| `CBv2LoopObserver`, `untargetedForwardCount` | `EngineScheduler` | Patch `0003`, which applies to `7933a0fa` unchanged (S10). The bracket's file, `EngineLoopV2+Qwen4Positions.swift`, is identical at both pins | None |
| `Qwen35Model`, `Qwen35TextModel`, `cbv2LayerKinds`, `newCacheV2`, `loraLayers` | `EngineScheduler`, `AdapterBank` | No public or open declaration changed in `MLXLLM/Models/Qwen35.swift`; its 580 changed lines are private or internal | None |
| `LayerwiseLanguageModel` | `Trainer` | Patch `0002`, rebased by P1 | The rebased `0002` keeps the protocol's public declarations character for character |
| Differentiable gated-delta path | `Trainer` | Patch `0001`, rebased by P1 | None beyond the rebase |
| `LLMModelFactory.loadContainer`, `ModelContainer.perform`, `#huggingFaceTokenizerLoader` | `BaseModel.load` | `LLMModelFactory.swift` unchanged | None; the provider never calls `BaseModel.load` |
| `LoRAContainer`, `invalidateCompiledTraces` | `AdapterStore`, `AdapterBank` | `MLXLMCommon/Adapters/` and `CompiledTrace.swift` unchanged | None |
| `MLXServerGenerationEvent` | `uli-node` only | Gains `case logprobs` (`MLXLMServer/Runtime/MLXServerEngine.swift:100`). `uli-node` only constructs events (`node/Sources/uli-node/NodeEngine.swift`, `streamChatCompletion`) and never switches over them | None; `uli-node` is not built in the provider and stays on `aee6ebb6` |
| `QuantizedLinear.init(weight:bias:scales:biases:groupSize:bits:mode:globalScale:)`, `MLXArray` | `AdapterQuantizedLinear` | MX `Source/MLXNN/Quantized.swift` adds `independentRowsForward` and a defaulted parameter on an internal method; the init is unchanged. `MLXArray` gains `sharingArray()` | None |

Two checks on paths that could skip uli's layers:

1. LM routes Qwen3.5 projections through `Qwen35BatchDecodeProjection.linear`. It calls the module's own forward unless a task-local scope is on (`MLXLLM/Models/Qwen35BatchDecodeProjection.swift:411`). Its fused branches accept only an exactly typed `QuantizedLinear` (`:396`, `:423`, and `MLXLLM/Models/Qwen35.swift:1865-1866`). The scope defaults to off (`Qwen35BatchDecodeProjection.swift:10`), and no provider source names `Qwen35BatchDecodeScope`. Serving therefore reaches `AdapterQuantizedLinear.callAsFunction` on every target projection. If a scope were on, a subclass would get per-row calls (`:428`), the wrapped layer would see a row-count mismatch, and design 0004 section 3.6 would fail the adapter rows closed.
2. With no binding, the wrapped layer returns `super.callAsFunction(x)` unchanged (`node/Sources/ULINode/AdapterLayer.swift`, `addLowRank`). M3-A2 checks this end to end on the real model.

### 10.4 Provider hook points at HEAD

Patch `0001-uli-research-hooks` adds one file and changes the sites below. With no host registered, every new line passes `nil` or does nothing.

New file `ProviderCore/Research/ULIResearch.swift`:

```swift
public enum ULIResearch {
    public static let flag = "DARKBLOOM_ULI_RESEARCH"
    public static let zeroLoadHeadroomFlag = "DARKBLOOM_ULI_ZERO_LOAD_HEADROOM"
    /// True only when `environment[flag]` is exactly "1".
    public static func isEnabled(
        _ environment: [String: String] = ProcessInfo.processInfo.environment) -> Bool
    /// 0 when `environment[zeroLoadHeadroomFlag]` is exactly "1", else `computed`.
    public static func loadHeadroomGb(
        _ computed: Double, environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Double
    /// Stores `host` when `isEnabled(environment)`, else does nothing. A later call replaces it.
    public static func register(
        _ host: any ULIResearchHost,
        environment: [String: String] = ProcessInfo.processInfo.environment)
    public static var host: (any ULIResearchHost)? { get }
    /// Tests only: sets or clears the host without reading the environment.
    static func setHostForTesting(_ host: (any ULIResearchHost)?)
}

public protocol ULIResearchHost: AnyObject, Sendable {
    /// Once per slot build, after the serving model is resolved and before backend
    /// preparation. A non-nil observer means the host attached to this slot.
    func slotWillBuild(
        modelId: String, modelDirectory: URL?, servingModel: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer, hasMTPAssistant: Bool) -> (any CBv2LoopObserver)?
    /// The engine of an attached slot exists. Not called when construction throws.
    func slotDidBuild(modelId: String, engine: any CBv2Engine)
    /// The slot left the server.
    func slotDidRetire(modelId: String)
    /// nil: not the host's model, and the provider proceeds unchanged. Throws ULIChatRefusal.
    func admitChat(model: String, hasMedia: Bool, hasTools: Bool) async throws -> ULIChatRoute?
    /// Every engine request id minted on any slot, before `engine.submit`.
    func bind(modelId: String, engineRequest: CBv2RequestID, admission: ULIChatAdmission?)
    /// Beside every removal of that id from the bridge's `idMap`.
    func unbind(modelId: String, engineRequest: CBv2RequestID)
}

public struct ULIChatRoute: Sendable {
    public let modelId: String              // the slot id that `acquire` receives
    public let admission: ULIChatAdmission? // nil for a base request
    public init(modelId: String, admission: ULIChatAdmission?)
}

/// One admitted adapter request. `release()` undoes the admission once; `transfer()` hands it
/// to a binding, after which `release()` does nothing. `deinit` releases if neither ran.
/// Equality is identity.
public final class ULIChatAdmission: @unchecked Sendable, Equatable {
    public let adapter: String
    public init(adapter: String, release: @escaping @Sendable () -> Void)
    public func release()
    public func transfer()
}

public struct ULIChatRefusal: Error, Sendable, Equatable {
    public let status: Int
    public let code: String
    public let message: String
    public init(status: Int, code: String, message: String)
}
```

Changed sites:

| Site at HEAD | Change |
|---|---|
| `ProviderCore/Inference/Engine/Factory/EngineV2Factory+Production.swift`, `assembleProductionBuild` (`:247-260`) | Last parameter `loopObserver: (any CBv2LoopObserver)? = nil`, passed as the last argument of `EngineV2(...)` (`:363-383`) |
| same file, `makeProductionBuild` (`:164-185`) | Last parameter `loopObserver: (any CBv2LoopObserver)? = nil`, forwarded to `assembleProductionBuild` (`:231-242`). `makeProductionEngine` is unchanged |
| `ProviderCore/Inference/Engine/Factory/EngineV2SlotFactory.swift`, `makeProductionBundle`, right after `let servingModel = prepared.servingModel` (`:273`) | When `makeEngineOverride == nil`: `uliObserver = ULIResearch.host?.slotWillBuild(...)`, with `tokenizer.inner` and `hasMTPAssistant: prepared.assistant != nil` |
| same function, the `makeEngine` closure (`:467-481`) | Passes `loopObserver: uliObserver` to `assembleProductionBuild` and keeps the build's `engine` in a local |
| same function, after `EngineV2Factory.makeBridge` returns (`:569-613`) | When `uliObserver != nil`: `ULIResearch.host?.slotDidBuild(modelId:engine:)` with that engine. `makeBridge` calls `makeEngine` exactly once (`ProviderCore/Inference/Engine/Factory/EngineV2Config.swift:182-186`), and resizing never rebuilds the engine |
| `ProviderCore/Server/StandaloneServer.swift`, slot removal in shutdown (`:715`) and in LRU eviction (`:1500`) | `ULIResearch.host?.slotDidRetire(modelId:)` after each removal |
| `EngineV2SlotFactory.makeProductionBundle` after `slotDidBuild`, and `StandaloneServer` where a built slot is unwound before it is published (`unwindBuiltSlotAndRegrow`, after the post-bridge KV check) | Amendment R5-1, 2026-10-31: `ULIResearch.host?.slotDidRetire(modelId:)` on every throw or unwind after `slotDidBuild`, so a slot that never serves releases its node and the next build can attach |
| same file, the `--local` load gate in `ensureModelLoaded` (`:1904-1917`) | The `headroomGb:` argument becomes `ULIResearch.loadHeadroomGb(<today's expression>)`. The KV gate and the reslice floor are untouched. The coordinator-mode gates in `ProviderCore/ProviderLoop+ModelLoading.swift` stay untouched, because M3 runs `--local` only |
| `ProviderCore/Inference/Engine/Bridge/EngineV2Bridge+Submission.swift`, both `submitTokenized` overloads (`:49-66`, `:117-145`) | Last parameter `uliAdmission: ULIChatAdmission? = nil`; the non-throwing overload forwards it. When it is non-nil, the request is translated with `cacheEnabled: false` (`:305-321`) |
| same file, right after `idMap[id] = cbv2Id` (`:696`) | `ULIResearch.host?.bind(modelId: modelId, engineRequest: cbv2Id, admission: uliAdmission)` for every submission. No suspension lies between this call and the `engine.submit` branches (`:812`, `:920-942`) |
| The four `idMap` removals: `recordFinish` (`EngineV2Bridge+Accounting.swift:48`), `dropRequest` (`:155`), refused-admission cleanup (`EngineV2Bridge+Admission.swift:217-220`), the rejected-submission `defer` (`EngineV2Bridge+Submission.swift:697-704`) | `ULIResearch.host?.unbind(modelId:engineRequest:)` beside each |
| `ProviderCore/Inference/Engine/Scheduler/MultiModelBatchSchedulerEngine+Translation.swift`, `ChatTemplateControls` (`:23-47`) | Gains `public var uliAdmission: ULIChatAdmission? = nil`; synthesized equality compares it by identity |
| `ProviderCore/Inference/Engine/Scheduler/MultiModelBatchSchedulerEngine.swift`, the text path's `bridge.submitTokenized` in `prepareCompletion` (`:1016-1039`) | Passes `uliAdmission: templateControls.uliAdmission`. The vision and cluster media paths (`:791`, `:1136`, `:1231`, `:1312`, `:1360`, `:1418`) pass nothing, because the host refuses adapter requests with media |
| `ProviderCore/Server/LocalChatRequest.swift` (`:7-14`) | `templateControls` becomes `var` |
| `ProviderCore/Server/LocalChatUploadResponder.swift`, `respond`, the single chat request after decoding (`:177-189`) | When `ULIResearch.host` is set: `try await host.admitChat(model: item.request.model, hasMedia:hasTools:)`. On a route it sets `item.request.model = route.modelId` and `item.templateControls.uliAdmission = route.admission`. On `ULIChatRefusal` it answers with the OpenAI error envelope at that `status` and `code`. The batch and Responses paths are unchanged, so `<base>:<adapter>` there stays an unknown model |

Patch `0002-uli-research-host`:

| Path | Content |
|---|---|
| `provider-swift/Package.swift` | Section 10.2 |
| new `provider-swift/Sources/ULIResearchHost/ULIProviderHost.swift` | `final class ULIProviderHost: ULIResearchHost` over at most one `HostedNode`, with `init(port: UInt16, bind: String, environment: [String: String], log: @escaping @Sendable (String) -> Void)`. `static func install(port: UInt16, bind: String, environment: [String: String] = ProcessInfo.processInfo.environment)` registers one host, logging to standard error, when `ULIResearch.isEnabled(environment)` |
| `provider-swift/Sources/darkbloom/Start/StartCommand+Modes.swift`, `runLocalStandalone`, before `runLocalStartupPreload` (`:125`) | `ULIProviderHost.install(port: port, bind: bind)`, so the startup preload's slot build already sees the host |

`ULIProviderHost` behaviour:

| Call | Behaviour |
|---|---|
| `slotWillBuild` | Attaches only when no slot is attached, `hasMTPAssistant` is false, and `servingModel` is a `Qwen35Model` that is not a `Qwen35MoEModel`, or a `Qwen35TextModel`. It builds `HostedNode(model:tokenizer:identity:options:)` with `HostedNode.identity(modelDirectory:)` and `HostedNode.Options.fromEnvironment`, logs `uli-research: attached <modelId> sites=<siteCount>`, and returns `node.loopObserver`. A refusal or a thrown error logs `uli-research: not attached <modelId>: <reason>` and returns nil. A node that never reached `slotDidBuild` is dropped by the next `slotWillBuild` |
| `slotDidBuild` | Casts the engine with `as? EngineV2` and calls `node.engineStarted` on it. An engine that is not an `EngineV2`, or a throwing `engineStarted`, logs `not attached` and drops the node |
| `slotDidRetire` | For the attached slot: `node.stop()`, then forget the node. The next eligible slot build attaches a new node with a new `instance`, so the hub re-sends the training job with its checkpoint (design 0005 sections 2.6 and 3.7) |
| `admitChat` | `HostedNode.route(model:baseID:)`. `.notHosted` returns nil. `.base` returns a route to the slot id. `.adapter(id)` refuses media (400 `media_unsupported`) and tools (400 `tools_unsupported`), awaits `node.admit(id)`, and returns a route whose admission's release calls `node.release(id)`. Errors map through `HostedNode.refusal(for:)` |
| `bind` | For the attached slot only: `admission?.transfer()`, then `node.bind(engineRequest, adapter:)` with the admitted id, or nil |
| `unbind` | For the attached slot only: `node.unbind(engineRequest)` |

### 10.5 Adapter attach on the vision path

1. uli's artifact declares `vision_config` (S7), so the slot factory resolves its serving model in `EngineV2SlotFactory.servingModel` (`ProviderCore/Inference/Engine/Factory/EngineV2SlotFactory+MTP.swift:52-125`). For an `MLXVLM.Qwen35` wrapper it calls `EngineV2VLMTextExtraction.extractTextModel` (`:108-116`).
2. Extraction builds a new `MLXLLM.Qwen35Model` from the checkpoint's text config, re-applies the quantization structure, and loads the wrapper's `language_model.*` arrays into it (`ProviderCore/Inference/Vision/EngineV2VLMTextExtraction.swift:145-186`). It is a separate module instance sharing only the immutable arrays (`:29-36`), with its inline MTP head forced off (`:205-212`).
3. That instance is `prepared.servingModel` (`EngineV2SlotFactory.swift:273`). The engine forwards through it as `CBv2SteppableLanguageModelAdapter(model)` (`EngineV2Factory+Production.swift:359-361`). The container's wrapper serves only the legacy vision forward.
4. `slotWillBuild` receives that instance. `HostedNode.init` builds `BaseModel(model:tokenizer:)` over it and then `AdapterBank(base:)`, which replaces each v1 target `Linear` in `loraLayers` with uli's subclass over the same arrays (`node/Sources/ULINode/AdapterBank.swift`, `init`). `Qwen35Model` is an `LLMModel` and therefore a `LoRAModel` (LM `MLXLLM/Models/Qwen35.swift:2986`, `MLXLLM/LLMModel.swift:8`).
5. The bank is installed after extraction and its load-time parity probe (`EngineV2VLMTextExtraction.swift:176-181`). It is installed before `prepareProductionBackend` (`EngineV2SlotFactory.swift:366`), the engine (`:468`), the bridge, and any warm-up or calibration request. Every engine forward therefore runs through uli's layers, and a forward with no binding computes the base output (design 0004 invariant M-2).
6. The only added memory is the adapters' own arrays; uli's layers reuse the quantized base arrays (design 0004 section 1.3).
7. The wrapper is never wrapped. Adapters do not apply to vision input in M3 (spec 0001 later goal L8), and the host refuses adapter requests with media.

### 10.6 Chat with an adapter through the provider

Naming follows design 0004: `model` is `<base>` or `<base>:<adapter>`, where `<base>` is the host's `baseID` (`ULI_BASE_ID`, default the slot's provider model id). The hub cuts at the first colon (`hub/api/nodes.go:155`).

```mermaid
sequenceDiagram
  participant H as uli hub
  participant R as LocalChatUploadResponder
  participant U as ULIProviderHost and HostedNode
  participant M as MultiModelBatchSchedulerEngine
  participant B as EngineV2Bridge
  participant E as EngineV2 loop
  H->>R: POST /v1/chat/completions, model base:x
  R->>U: admitChat(model)
  U-->>R: route(slot id, admission x) after the cap wait and any load
  R->>M: model = slot id, templateControls.uliAdmission = x
  M->>B: submitTokenized(uliAdmission x), cacheEnabled false
  B->>B: mint engine id E
  B->>U: bind(E, admission x)
  B->>E: engine.submit(E)
  E->>U: targetForwardWillBegin(rows: [E, ...])
  U->>U: AdapterBank.bindRows from the bound adapters
  E->>U: targetForwardDidEnd()
  B->>U: unbind(E) at recordFinish
```

Rules:

1. Admission runs before the provider acquires the slot. It validates the id and refuses an adapter the store lacks or the trainer holds. It waits, oldest first, while `maxAdaptersPerBatch` (4) distinct adapters are admitted or bound. It loads a non-resident adapter on the training thread at the next idle call or forward boundary (design 0004 amendment 4), then pins it.
2. The bridge binds every engine request id it mints, base requests with nil. Seeded requests reuse their engine id after they end (`ProviderCore/Inference/Engine/Bridge/EngineV2Bridge+Identity.swift:61-74`), so rebinding at every submission means a stale entry never applies an adapter to a later request.
3. The binding exists before the request's first forward: `bind` returns before `engine.submit` enqueues the request on the engine queue, and the observer reads bindings under the scheduler's lock.
4. In `targetForwardWillBegin(rows:)` the observer maps each row's id to its bound adapter and calls `AdapterBank.bindRows`, as `EngineScheduler.willBegin` does for its own records today. An unbound id is a base row.
5. A bound request counts as outstanding, so no training piece starts between its `bind` and its `unbind` (design 0004 invariant N-5).
6. Adapter requests are submitted with `cacheEnabled: false`. The engine's per-request gate then neither looks up nor donates their KV (LM `MLXLMCommon/ContinuousBatchingV2/CBv2Contracts.swift:94-98`, `EngineV2.swift:1665`, `EngineLoopV2.swift:5791`). Base requests keep the provider's caching.
7. Refusals use uli-node's statuses and codes (`node/Sources/uli-node/NodeEngine.swift`, `NodeHTTPError.from`), so the hub passes them through unchanged:

| Condition | Status | `code` |
|---|---|---|
| The adapter id fails the id rule | 400 | `invalid_adapter_id` |
| An adapter request with image, video or audio content | 400 | `media_unsupported` |
| An adapter request with `tools` | 400 | `tools_unsupported` |
| The adapter is not in the host's store | 404 | `adapter_not_found` |
| The adapter is attached to the trainer | 409 | `adapter_training` |
| An unbracketed forward or a row fault happened earlier | 409 | `adapters_disabled` |
| Every resident adapter is pinned | 429 | `engine_capacity` |
| The host is stopping | 503 | `stopped` |
| Any other error | 500 | `internal_error` |

8. There is no fetch on a cache miss. Design 0005 section 3.6 lives in `uli-node`'s `NodeEngine`, which the provider does not build. In M3 one provider trains and serves its own adapter, so a miss answers 404.
9. An admitted adapter request renders its prompt with `enable_thinking` false, whatever thinking control it carries (`enable_thinking`, `chat_template_kwargs`, `reasoning.enabled`, `reasoning_effort`). uli trains with thinking off (`node/Sources/ULINode/Hub/ChatTraining.swift:72`), and the provider renders Qwen3.5 with thinking on by default. The rule sits first in `MultiModelBatchSchedulerEngine.templateAdditionalContext`, which every local chat render calls, and keys on `controls.uliAdmission`, so base requests keep the provider's rules unchanged. The reasoning parser is seeded from the rendered prompt's tail (`ReasoningPromptProbe.swift`), so it follows the closed think block with no further change. Test R13. Approved by Wisdom Okechukwu on 2026-10-31.

### 10.7 Routes, server and port

The hub reaches a node only at the heartbeat's `url` plus `/v1/chat/completions` (`hub/api/nodes.go:182-200`), and the node opens no job route (design 0005 section 3.1). The provider therefore serves one route for uli:

| Direction | Route | Served by |
|---|---|---|
| Hub to provider | `POST /v1/chat/completions`, JSON and SSE | The provider's local server: MLXLMServer's router behind `LocalChatUploadResponder` (`ProviderCore/Server/LocalInferenceHTTP.swift:68-196`) |
| Provider to hub | Every route of design 0005 section 3.2 | uli's `JobRunner` and `HubClient` in process, started by `HostedNode.engineStarted` |

Every M3 run starts the provider as `darkbloom start --local --no-auth --port 8000 --model <provider model id>`, with `[backend] mtp_mode = "off"` in the provider config.

- Port 8000 is the prod build's default (`provider-swift/Sources/ProviderBuildEnvironment/Identity.generated.swift:133-140`), and the manifest builds prod unless `DARKBLOOM_RELEASE_ENVIRONMENT` says otherwise (`provider-swift/Package.swift:10-11`). The bind defaults to `127.0.0.1` (`StandaloneServer.swift:96-98`). The hub keeps `127.0.0.1:8080` (design 0005 section 2.9).
- `--no-auth` (`darkbloom/Start/StartCommand.swift:53-54`) is required. The hub's proxy deletes `Authorization` before forwarding (`hub/api/nodes.go:201`), and the local endpoint otherwise demands its own bearer token (`darkbloom/Start/StartCommand+Modes.swift:61-66`).
- `mtp_mode = "off"` (`ProviderCore/Config/ProviderConfig.swift:397`, default `auto` at `:455`) is required. Under `auto`, `qwen3_5` heads self-activate (`:77-93`), MTP rounds skip patch `0003`'s bracket (design 0004 section 2.2), and the host refuses a slot with an assistant. With `off`, the slot factory loads no assistant, because it loads one only from a prepared artifact (`EngineV2SlotFactory+MTP.swift:175-200`) [INFERENCE: `off` yields no artifact]. M3-A2's attach check confirms it on the real model. The engine's kill switch `DARKBLOOM_CBV2_MTP` (LM `MLXLMCommon/ContinuousBatchingV2/MTP/MTPContractsV2.swift:582`) is not relied on.
- `--local` has no idle unload (no idle-timeout code under `ProviderCore/Server/`), so the model stays loaded while a job trains with no requests.
- The release-build scrubber removes a fixed list of variables (`ProviderCore/Security/EnvironmentScrubber.swift:10-24`), none of them uli's.

The host reads its environment only when `DARKBLOOM_ULI_RESEARCH=1`:

| Variable | Default | Meaning |
|---|---|---|
| `ULI_BASE_ID` | the slot's provider model id | Heartbeat `base`, and `<base>` in chat model names |
| `ULI_HUB_URL` | unset | Hub base URL. Unset runs no `JobRunner`, as M3-A2 and L2 need |
| `ULI_API_KEY` | `~/.uli/hub/api-key` | Hub key, read as `uli-node` reads it (`node/Sources/uli-node/NodeCLI.swift`, `hubKey`). Required when `ULI_HUB_URL` is set |
| `ULI_NODE_ID` | `darkbloom-local` | Heartbeat `node` |
| `ULI_ADVERTISE_URL` | `http://127.0.0.1:<port>` when the bind is `127.0.0.1` or `0.0.0.0`, else `http://<bind>:<port>` | Heartbeat `url` |
| `ULI_ADAPTERS_DIR` | `~/.uli/node/adapters` | The adapter store |
| `ULI_JOBS_DIR` | `~/.uli/node/jobs` | Job folders, wiped at start by `JobRunner.run` |

`HostedNode.identity(modelDirectory:)` applies uli-node's rule (`NodeCLI.swift`, `load`) to the directory with symlinks resolved: `artifact` is its last path component, and `revision` and `weightHash` come from `ModelProbe.probe`. The provider finds models in the Hugging Face cache layout (`provider-swift/Sources/ProviderCoreFoundation/ModelScanner.swift:81-107`). A snapshot directory symlinked to `~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp` gives M2's identity, so M2's adapters load.

### 10.8 uli's side: declarations

```swift
// EngineScheduler.swift: hosted mode, declared in the class body.
public final class EngineScheduler {
    /// Builds no engine. Pass `loopObserver` to the host's EngineV2 initializer, call
    /// `attachEngine(_:)` once, then `start()`. Reads only `maxAdaptersPerBatch` and
    /// `trainingHeadroomBytes` from `config`.
    public init(hosting base: BaseModel, bank: AdapterBank, store: AdapterStore,
                config: EngineSchedulerConfig = .init(), gate: TrainingGate) throws
    public var isHosted: Bool { get }
    /// The observer this scheduler answers through, in both modes.
    public var loopObserver: any CBv2LoopObserver { get }
    /// Hosted only, once; otherwise ULIError.invalidConfig.
    public func attachEngine(_ engine: EngineV2) throws
    /// Validates, waits for room under `maxAdaptersPerBatch`, loads at the next idle call or
    /// forward boundary if needed, and pins. Consumed by one `bindHosted` naming the adapter,
    /// or returned by `releaseHosted`.
    public func admitHosted(_ adapter: AdapterID) async throws
    public func releaseHosted(_ adapter: AdapterID)
    /// Every request the host submits to the engine, before its submit. Rebinding a bound id
    /// replaces its binding and returns the old binding's admission.
    public func bindHosted(_ id: CBv2RequestID, adapter: AdapterID?)
    /// The host dropped the request: removes its binding and returns its admission.
    /// Unknown ids do nothing.
    public func unbindHosted(_ id: CBv2RequestID)
}

// Hub/HostedNode.swift (new)
public final class HostedNode: @unchecked Sendable {
    public enum Route: Sendable, Equatable { case notHosted, base, adapter(AdapterID) }
    public struct Refusal: Sendable, Equatable {
        public var status: Int
        public var code: String
        public var message: String
    }
    public struct Options: Sendable {
        public var baseID: String
        public var advertisedURL: String
        public var adaptersDirectory: URL     // ~/.uli/node/adapters
        public var jobsDirectory: URL         // ~/.uli/node/jobs
        public var hubURL: URL?               // nil: no JobRunner
        public var apiKey: String?
        public var nodeID: String             // "darkbloom-local"
        public var maxAdaptersPerBatch: Int   // 4
        public init(baseID: String, advertisedURL: String,
                    adaptersDirectory: URL = HostedNode.defaultAdaptersDirectory,
                    jobsDirectory: URL = HostedNode.defaultJobsDirectory,
                    hubURL: URL? = nil, apiKey: String? = nil,
                    nodeID: String = "darkbloom-local", maxAdaptersPerBatch: Int = 4)
        /// The table of section 10.7. ULIError.invalidConfig for ULI_HUB_URL with no key.
        public static func fromEnvironment(
            _ environment: [String: String], defaultBaseID: String, advertisedURL: String
        ) throws -> Options
    }
    public static let defaultAdaptersDirectory: URL
    public static let defaultJobsDirectory: URL
    /// `baseID` exactly: `.base`. `baseID + ":" + id`: `.adapter`, after
    /// `AdapterStore.validate`, which throws `invalidAdapterID`. Anything else: `.notHosted`.
    public static func route(model: String, baseID: String) throws -> Route
    /// The table of section 10.6, rule 7.
    public static func refusal(for error: Error) -> Refusal
    public static func identity(modelDirectory: URL) throws -> BaseIdentity
    /// Accepts a `Qwen35Model` that is not a `Qwen35MoEModel`, or a `Qwen35TextModel`; else
    /// ULIError.invalidConfig. Installs the bank on `model` (`alreadyInstalled` on a second
    /// node), opens the store with `maxResident` = `maxAdaptersPerBatch + 1`, and builds
    /// `EngineScheduler(hosting:)` with `TrainingGate.live()`.
    public init(model: any LLMModel, tokenizer: any MLXLMCommon.Tokenizer,
                identity: BaseIdentity, options: Options) throws
    public var options: Options { get }
    public var loopObserver: any CBv2LoopObserver { get }
    public var scheduler: EngineScheduler { get }
    public var store: AdapterStore { get }
    /// Wrapped projections, for the attach log line.
    public var siteCount: Int { get }
    /// `attachEngine`, then `start`, then with a hub a `JobRunner` whose `run()` task it owns.
    public func engineStarted(_ engine: EngineV2) throws
    public func admit(_ adapter: AdapterID) async throws
    public func release(_ adapter: AdapterID)
    public func bind(_ id: CBv2RequestID, adapter: AdapterID?)
    /// Also records one finished request in the node's RequestMeter.
    public func unbind(_ id: CBv2RequestID)
    /// Cancels and awaits the runner, then stops the scheduler. Never shuts the engine down.
    public func stop() async
}
```

Hosted-mode behaviour of `EngineScheduler`:

| Member | Hosted mode |
|---|---|
| `submit`, `stream` | Fail at once with `ULIError.invalidConfig`; the host submits |
| `cancel(_:)` | `EngineV2.cancel` on the attached engine, never from inside an idle call |
| `start()` | Starts the training thread and skips `Memory.cacheLimit` (`node/Sources/ULINode/EngineScheduler.swift`, `start`), so the provider's MLX limits stand |
| `stop()` | Stops training, fails waiting admits with `stopped`, drops bindings and pins. Never calls `EngineV2.shutdown` |
| `queueDepth` | Bound requests plus waiting admits |
| `stats` | As in owned mode; zeros before `attachEngine` |
| The idle call | Unchanged: adapter loads, `runOnIdle` closures and training pieces under the same refusals (design 0004 section 2.5; design 0005 section 3.5) |
| Failing closed | A row fault or an unbracketed forward cancels the bound adapter requests at the engine and refuses later admits with `adapterRowMismatch`; base rows continue (design 0004 section 3.6) |

Design 0004 section 10 gains these members. No existing signature or owned-mode behaviour changes, so `JobRunner`, `uli-node` and `uli-bench` compile unchanged.

### 10.9 Tests

Every suite keeps the tripwire: zero tests run, or any skipped test, fails the run. Ids name tests, not milestones.

| Group | File | Needs the real model |
|---|---|---|
| HS1 to HS10 | new `node/Tests/ULINodeTests/HostedSchedulerTests.swift` | No |
| HN1 to HN6 | new `node/Tests/ULINodeHubTests/HostedNodeTests.swift` | No |
| R1 to R11, L1 | `provider-swift/Tests/ULIResearchTests/` in patch `0003` | No |
| M3-A1 | `scripts/m3/` | No; it needs both provider builds |
| M3-A2, L2, P1 | `scripts/m3/` | Yes |
| M3-A3 to M3-A7 | `demo/m3-provider.sh` | Yes |

#### 10.9.1 Hosted scheduler

Fixture: `TinySupport.makeBase()`, `AdapterBank(base:)`, a store in a temporary directory, and a gate that allows everything. The engine is built the way `EngineScheduler.init` builds its own, with the same scheduler and loop config, plus `loopObserver: scheduler.loopObserver`. Adapters X and Y are design 0004 section 11.2's. Unless stated, `maxAdaptersPerBatch` is 4 and the store's `maxResident` is 5.

| Id | Input | Expected |
|---|---|---|
| HS1 | Hosted scheduler attached and started; trainer attached with `TrainingConfig(maxTokens: 64, accumulation: 2, seed: 0, epochs: 1000)` and `TinySupport.examples(8)`; no requests | Within 10 s, `stats.piecesRun` reaches 50 and equals the idle calls that ran work |
| HS2 | X stored; `admitHosted(X)`, `bindHosted(1, adapter: X)`, `bindHosted(2, adapter: nil)`; then `CBv2Request` ids 1 and 2 (prompts 0 and 1, greedy, `maxTokens` 8) submitted to the engine at once | Some `forwardBegin` in `eventLog` holds both 1 and 2. Request 1's tokens equal an owned `EngineScheduler`'s tokens for prompt 0 with X on a fresh tiny base of the same seed; request 2's equal its base tokens for prompt 1 |
| HS3 | Trainer attached; `bindHosted(7, adapter: nil)`; nothing submitted | Over 300 ms `stats.piecesRun` does not change and `queueDepth` is 1. After `unbindHosted(7)`, pieces resume within 1 s and `queueDepth` is 0 |
| HS4 | `admitHosted` of `nope`, not stored; of `../x`; of the trainer's adapter T; of X after `testForceUntargetedForwards(1)` | `unknownAdapter`; `invalidAdapterID`; `adapterNotServable(T)`; `adapterRowMismatch` |
| HS5 | `maxAdaptersPerBatch` 1, `maxResident` 2; Y imported and not resident; engine idle; `admitHosted(Y)`; then the store acquires and releases A, then B | `loadDurationsNanos` gains one entry before `admitHosted` returns; Y stays in `store.residentIDs` through both acquisitions |
| HS6 | A, B, C and D admitted and not released; then `admitHosted(E)` | E's admit has not returned after 200 ms; after `releaseHosted(A)` it returns within 1 s |
| HS7 | `maxAdaptersPerBatch` 1, `maxResident` 2; four rounds of `admitHosted(X)`, `bindHosted(n, adapter: X)`, `unbindHosted(n)`; then `admitHosted(A)`; then the store acquires and releases B | `admitHosted(A)` returns at once; acquiring B evicts X, not A |
| HS8 | One `admitHosted(X)`, then `bindHosted(5, adapter: X)`, then `bindHosted(5, adapter: nil)`; then admits of A, B, C, D | `queueDepth` is 1 after the rebind; all four admits return at once |
| HS9 | Hosted `stop()` while an admit waits behind four others; then a base `CBv2Request` submitted to the engine | The waiting admit fails with `stopped`; the request completes with 8 tokens; no idle call after `stop()` runs a piece |
| HS10 | `submit(_:)` on a hosted scheduler; `attachEngine` called twice; `attachEngine` on an owned scheduler | The handle fails with `invalidConfig`; the second call throws `invalidConfig`; `invalidConfig` |

#### 10.9.2 Hosted node

Fixture: a tiny base, and `HubTestSupport`'s fake hub where a test needs a hub.

| Id | Input | Expected |
|---|---|---|
| HN1 | `route(model:baseID:)` with `baseID` `qwen` and `model` `qwen`; `qwen:x`; `other`; `other:x`; `qwen:A/../b`; `qwen:` | `.base`; `.adapter(x)`; `.notHosted`; `.notHosted`; throws `invalidAdapterID`; throws `invalidAdapterID` |
| HN2 | `refusal(for:)` for every row of section 10.6 rule 7 that names a `ULIError`, and for an unrelated error | Each status and code as in the table; 500 `internal_error` |
| HN3 | `HostedNode(model:)` over a fresh tiny `Qwen35TextModel`; then a second node over the same model | `siteCount` is above 0 and equals the number of `AdapterLayerProtocol` modules in the model's `namedModules()`; the second init throws `alreadyInstalled` |
| HN4 | `Options.fromEnvironment` with `[:]`; with `ULI_HUB_URL` set, no `ULI_API_KEY`, and `HOME` an empty temporary directory; with every variable of section 10.7 set | The defaults of section 10.7 with `hubURL` nil; throws `invalidConfig`; every field from its variable |
| HN5 | Hub set to the fake hub; a tiny engine built with `loopObserver: node.loopObserver`; `engineStarted`; the fake hub assigns a 16-row, 1-epoch job | Within 120 s the job reports `succeeded`, the adapter PUT's sha256 equals the stored file's, the jobs directory is empty, and every heartbeat's `url` equals `options.advertisedURL` |
| HN6 | Three `bind` and `unbind` pairs, then one heartbeat | `load.requestsPerMinute` is 3.0 |

#### 10.9.3 Provider hooks

A fake host records every call in order; tests set it with `ULIResearch.setHostForTesting` and clear it afterwards. The tiny Qwen3.5 fixture is an `MLXVLM.Qwen35` built from a minimal JSON `Qwen35Configuration` (LM `MLXVLM/Models/Qwen35.swift:31`, `init(_:)` at `:1818`) with random weights. Its `config.json` and weights go into a temporary directory, and it passes through `EngineV2VLMTextExtraction.extractTextModel(from:modelDirectory:)`.

| Id | Input | Expected |
|---|---|---|
| R1 | `isEnabled` with `[:]`, and with `DARKBLOOM_ULI_RESEARCH` set to `1`, `0`, `true`, ` 1` and the empty string | false, true, false, false, false, false |
| R2 | `register(fake, environment:)` with the flag unset, then with it `1` | `host` is nil, then `fake` |
| R3 | `loadHeadroomGb(2.5, environment:)` with `[:]`; with only `DARKBLOOM_ULI_RESEARCH` `1`; with only `DARKBLOOM_ULI_ZERO_LOAD_HEADROOM` `1`; with both `1` | 2.5; 2.5; 0; 0 |
| R4 | The tiny extracted model; `EngineV2Factory.makeProductionBuild(..., loopObserver: recorder)`; wait 300 ms | The recorder logs at least one `engineDidBecomeIdle`. A second build with no observer leaves a second recorder untouched |
| R5 | `EngineV2SlotFactory.makeProductionBundle` over the tiny fixture's container, with the fake host returning a recorder; then again with `makeEngineOverride` set | First run: `slotWillBuild` once, with `servingModel` identical (`===`) to the extracted instance and `hasMTPAssistant` false, then `slotDidBuild` once with the bridge's engine, in that order. Second run: no host call |
| R6 | `EngineV2Factory.makeBridge` over a scripted engine that records each `CBv2Request`; `submitTokenized(..., uliAdmission: A)`, then a base `submitTokenized` | The host logs `bind(E1, A)` before the scripted engine receives E1, and `bind(E2, nil)` before E2. E1's `prefixCacheEnabled` is false; E2's equals that of the same submission with no host |
| R7 | As R6; both requests finish; then a third submission refused before the engine accepts it (the scripted engine throws on submit) | `unbind(E1)` and `unbind(E2)` exactly once each, after their terminals; the refused submission's minted id is unbound once |
| R8 | `makeLocalInferenceApplication` under HummingbirdTesting, with an `acquire` that records its model id and throws `modelNotLoaded`; the fake host routes `tiny` and `tiny:x`. POST chat with `model` `tiny:x`; `tiny`; `other`; `tiny:x` with an `image_url` part; then `tiny:x` with the fake's `admitChat` throwing `ULIChatRefusal(status: 404, code: "adapter_not_found", ...)` | `acquire` receives `tiny`, `tiny`, `other`, `tiny`; the fourth `admitChat` gets `hasMedia` true; the last request answers 404 with `error.code` `adapter_not_found`, and `acquire` is not called for it |
| R9 | Flag unset and no host: R6 and R8 again | No host call; `acquire` receives `tiny:x` unchanged; E1's `prefixCacheEnabled` equals the base submission's |
| R10 | `StandaloneServer.installSlotForTesting` with a scripted slot, then `evictLRUIdleSlotForTesting()` | The fake host logs `slotDidRetire` for that model id exactly once |
| R12 | A slot build that throws after `slotDidBuild` (from `requireServiceableOrdinaryGrant`, and separately an unwind after the post-bridge KV check), then a second build of the same model with `ULIProviderHost` installed | The fake host logs `slotDidRetire` once for the abandoned slot; with the real host, the second build attaches (`slotWillBuild` returns an observer) and an adapter route goes to the new node |
| R13 | `MultiModelBatchSchedulerEngine.templateAdditionalContext` for a `qwen3_5` request, with and without `uliAdmission`, under no thinking control, `enable_thinking` true, `reasoning.enabled` true and `reasoning_effort` `high` | With an admission the context holds `enable_thinking` false in every case. Without one the result equals the unpatched rule: the key is absent with no control and with `reasoning_effort` `high`, and true with `enable_thinking` true or `reasoning.enabled` true |
| R11 | `ULIProviderHost(port: 8000, bind: "127.0.0.1", environment:, log:)` with `ULI_ADAPTERS_DIR` and `ULI_JOBS_DIR` temporary directories and a recording `log`. `slotWillBuild` over the tiny extracted model with `hasMTPAssistant` true; again with it false; then for a second slot. Then `admitChat` with `<base>:x` and `hasMedia` true; with `hasTools` true; with `<base>:nope` and neither | nil; an observer, with `uli-research: attached` logged; nil for the second slot; `ULIChatRefusal` 400 `media_unsupported`; 400 `tools_unsupported`; 404 `adapter_not_found` |
| L1 | The tiny extracted model; `HostedNode` over it; `makeProductionBuild(..., loopObserver: node.loopObserver)`; `engineStarted`. Adapter Z created in the bank with every `lora_b` uniform in [-0.05, 0.05] (seed 12) and saved to the store. Prompts 0 to 3, 12 tokens each; per prompt, ids 1 (admitted and bound to Z) and 2 (bound to nil) submitted to the engine at once, greedy, `maxTokens` 8 | Z's tokens differ from the base request's for at least one prompt. Every base request's tokens equal the same prompt's tokens on a second fixture extracted with no host. The wrapper's own text forward on prompt 0 gives bit-identical logits before and after the node's install. `untargetedForwardCount` is 0 |

L1 is pre-mortem rank 2's logits test, without the real model.

#### 10.9.4 Black-box checks of the built binary

The comparisons are functions with their own offline unit tests in `scripts/m3/`, so a broken comparison fails without a model or a build.

| Id | Procedure | Pass |
|---|---|---|
| M3-A1 | `scripts/check-patches.sh`. Build the unpatched tree and run `PROVIDER_TEST_SHARD=1/1 PROVIDER_TEST_REPORT_DIR=<dir> make provider-test`, so the runner writes xUnit reports (`scripts/run-provider-tests.sh:46-60`, repository root). Build the patched tree and run the same with `DARKBLOOM_ULI_RESEARCH` unset | Both builds succeed. Both runs execute more than 0 tests and skip 0. Every test name in the unpatched reports appears in the patched reports with the same outcome. Names only in the patched reports are exactly the `ULIResearchTests` suite, all passing |
| M3-A2, 16 GB form | The patched build in both arms, with `mtp_mode = "off"` and `DARKBLOOM_ULI_ZERO_LOAD_HEADROOM=1`. Arm 1 has the research flag unset; arm 2 has `DARKBLOOM_ULI_RESEARCH=1` and no `ULI_HUB_URL`. Requests: the first 20 rows of `~/.uli/data/banking77/heldout.chat.jsonl`, each sent as its user message alone, as `uli eval` builds a request without `--system-file` (`hub/cli/commands.go`, `runEval`). They go one at a time, to `model` `<base>`, with `temperature` 0, `max_tokens` 64 and `logprobs` true | Arm 2's standard error holds `uli-research: attached`. For all 20 rows, `message.content` and the list of `logprobs.content[*].token` are identical across arms. Any HTTP error or missing field fails the run |
| M3-A2, exit form | Arm 1 the unpatched build, arm 2 the patched build with the research flag; no headroom switch; otherwise as above, on the 24 GB Mac | As above. It runs inside M3-A6 |
| L2 | The patched build, research flag on, no hub. M2's Banking77 adapter directory is copied into `ULI_ADAPTERS_DIR` before start. The 20 M3-A2 rows with `model` `<base>:<adapter>` and with `<base>` | At least 1 of 20 answers differs; the count is recorded |
| P1, prompt parity | The 20 M3-A2 requests to `uli-node` on its `aee6ebb6` build, then to the patched provider, one server at a time | `usage.prompt_tokens` is equal for all 20. A difference stops M3-A3 until it is explained |

### 10.10 Changes to this design and to shipped contracts

Approved by the approver, 2026-10-31, with change 10 added. Each is deliberate.

1. Section 5.1 named d-inference patch `0002` "uli-job-routes": "the design 0005 node routes on the local server, compiled only when the research flag is set". The node opens no job route (design 0005 section 3.1), and the hub calls only `/v1/chat/completions` (`hub/api/nodes.go:182-200`). Patch `0002` is therefore `0002-uli-research-host`: the package graph, the `ULIResearchHost` target and its registration. Every patch is compiled in and inert while `DARKBLOOM_ULI_RESEARCH` is not `1`, so one patched build serves M3-A1 and M3-A2.
2. A third d-inference patch, `0003-uli-research-tests`, holds the provider-side tests, so test and implementation tracks own different files.
3. Section 5.2 put the glue in patch `0002`. Most of it is uli's MIT code instead: `HostedNode` and `EngineScheduler`'s hosted mode. Patch `0002` keeps only the code that names provider types.
4. M3-A1's "matches the unpatched baseline's counts" is checked by test name. The patched suite also holds `ULIResearchTests`, so raw counts differ by exactly that suite.
5. M3-A2 cannot run the unpatched provider on 16 GB, whose load gate refuses the model (S8). Its 16 GB form compares the patched build with the research flag off and on. The exit form, against the unpatched build, runs inside M3-A6.
6. D3's switch reads its own variable, independent of `DARKBLOOM_ULI_RESEARCH`, so the 16 GB form of M3-A2 can load the model in both arms. It acts only on the `--local` load gate.
7. Every M3 run sets `[backend] mtp_mode = "off"`, and the host refuses a slot with an MTP assistant.
8. Adapter requests through the provider are text only, carry no tools, skip the prefix cache, and get no fetch on a cache miss (section 10.6). Base requests keep every provider behaviour.
9. Design 0004 section 10 gains `EngineScheduler`'s hosted members. Design 0005 section 8 is unchanged: `JobRunner` takes an `EngineScheduler`, hosted or not.
10. M3-A1's suite runs on the rented Mac, on macOS 27 with Xcode 27. The provider's test targets link `DarkbloomClusterRuntime`, which reads `vm_statistics64` fields that exist only in the macOS 27 SDK, so the suite does not compile on the development Mac's SDK 26.5. The provider itself builds there with d-inference patch `0000`, which makes two closures name a shadowed property through `self` so the code compiles on Swift 6.3, the minimum its build guide states.

### 10.11 Pre-mortem additions

| Reason M3 would fail | Mitigation in this section |
|---|---|
| An adapter request reaches the engine without its binding and is served as base | The admission rides an explicit parameter, not a task-local. R6 asserts bind before submit; L1 and L2 assert changed tokens |
| A seeded engine id, reused after a request ends, inherits an adapter | Every submission rebinds its id, base requests with nil (section 10.6, rule 2); R6, R7 |
| An adapter request leaks KV into a base request through the prefix cache | Adapter requests submit with `cacheEnabled: false`; R6 |
| MTP rounds bypass the bracket | `mtp_mode = "off"`, the host's refusal of a slot with an assistant, and `untargetedForwardCount`, which fails adapter requests closed |
| The provider renders prompts differently from training, and M3-A5 drops | P1, before M3-A3 |
| SwiftPM turns the identity warning into an error | The two variables name one location per identity (section 10.2) |

### 10.12 Open questions

1. The provider's `libs/mlx-swift` gitlink at `6ffeaf06c` is unread: the harness refuses git commands on the darkbloom checkout, and the snapshot's `libs/` is empty. LM asks for `c633d221`, which section 10.3 checked. P1's bootstrap records the gitlink; a different commit needs the mlx-swift row of section 10.3 checked again.
2. Whether the `--local` reslice floor (`StandaloneServer.swift:1210-1251`) and the KV gate admit requests on 16 GiB once the load headroom is zero. S8's 10.8 GiB is arithmetic; the first development run answers it.
3. Whether `scripts/provider-test-shards.py` (repository root) schedules a suite it has no weight for. If it does not, patch `0003` adds `ULIResearchTests` to its weights.
4. The minimal `Qwen35Configuration` for the tiny fixture is not written down here. If T18 cannot build it, T18 says so and L2 becomes the only logits gate.
5. Whether a KV guard can retire the `--local` slot mid-job, and whether the server reloads it with no request pending. The host treats a retire as a node restart, and M3-A3 records every retire.
6. Whether non-streaming local responses carry `logprobs.content[*].token`. M3-A2 fails loudly when the field is missing, rather than comparing text alone.
7. M3-A3 to M3-A7 have pass rules (section 6) but no step-by-step procedure like design 0005 section 7. Track E's `demo/m3-provider.sh` waits for that procedure, written as an amendment to this design with the run line of section 10.7.

Tracks for waves 17 and 18 are in the M3 section of [docs/TASKS.md](../TASKS.md).

### 10.13 Amendment: the M3-A3 to M3-A7 procedure (answers question 7)

Approved by Wisdom Okechukwu on 2026-10-31.

`demo/m3-provider.sh` runs on the rented 24 GB Mac. It builds nothing and fails if the hub binary, the `uli` CLI or the patched provider is missing. No other load runs on the Mac. The cloud Mac's SwiftPM 6.4 defaults to the `swiftbuild` system, which compiles `.metal` files and needs Xcode; every provider build there uses `swift build --build-system native` with the prebuilt metallib, as the local Swift 6.3 build does by default.

1. Start the hub in a temporary directory as in design 0005 section 7.1. Start the patched provider with the run line of section 10.7, `DARKBLOOM_ULI_RESEARCH=1`, `ULI_HUB_URL=http://127.0.0.1:8080`, `ULI_BASE_ID` equal to the provider model id, and without `DARKBLOOM_ULI_ZERO_LOAD_HEADROOM`. Wait for `uli-research: attached` on standard error and for the node in `uli nodes`.
2. A4's paired arm without training: 120 streamed requests to `http://127.0.0.1:8000/v1/chat/completions`, one started every 5 s (0.2 per second), model `<base>`, temperature 0, `max_tokens` 16, user messages from `heldout.chat.jsonl` in order. Time to first token is the time from sending to the first SSE chunk with non-empty `delta.content`.
3. `uli submit ~/.uli/data/banking77/train.chat.jsonl --base <base> --name m3-banking77-<UTC date and time>`, defaults equal to A1 round 2.
4. A4's training arm: once the job reports `updates` of at least 10, the same 120 requests as step 2.
5. `uli watch` until the job ends. Then `uli eval <base>:<name> heldout.chat.jsonl --every 5 --record <name>`, then `scripts/m3/collect.py` for the 20 M3-A2 rows with model `<base>`.
6. Check A10's live part as in design 0005 section 7.2 step 6, against `ULI_JOBS_DIR` and `~/.uli/node/`, and against the provider log.

| Test | Pass |
|---|---|
| M3-A3 | The job reaches `succeeded` with `updates` equal to `totals.updates` and as many losses, with no command between steps 3 and 5 other than the scripted load. The provider log holds no line matching `unhealthy` (case-insensitive). Every `uli-research: attached` and slot retire line is recorded |
| M3-A4 | p99 time to first token of step 4 minus p99 of step 2 is at most 0.25 s. All 240 requests answer 200 |
| M3-A5 | Adapter accuracy on the 100 rows is between 87 and 93. The 20 base rows of step 5 pass `scripts/m3/check_a2.py` against arm 1 of the M3-A2 exit form |
| M3-A6 | M3-A3 to M3-A5 pass in this run, on 24 GB, without the headroom switch |
| M3-A7 | `ULI_JOBS_DIR` is empty after the job, and none of 20 training queries of 30 characters or more appears under `~/.uli/node/` or in the provider log (`grep -rF`) |

Decisions from the first cloud runs, approved by Wisdom Okechukwu on 2026-10-31:

- `ULI_BASE_ID` is the provider model id (`Qwen3.5-9B`), because base requests must name the model the provider serves.
- Every request through the provider carries `"enable_thinking": false`: `collect.py`, the TTFT load and `uli eval`. The provider renders Qwen3.5 with thinking on by default (`ChatTemplateControls+Decoding.swift:7` reads the flag), while uli trains and serves with it off (`ChatTraining.swift:72`, `NodeEngine.swift:260`). Without it P1 failed on all 20 rows by exactly 2 prompt tokens; with it row 0 counted 21 tokens on both servers. uli-node ignores the field.
- Before each provider start the run drops the page cache with `sudo purge`. A load was refused with `token_budget_exhausted` until the cache from an earlier model load was dropped.

The run has no kill and resume step; M2's A7 measured resume. Expected wall time is about 7.5 h, most of it training [INFERENCE: A1 round 2 trained in 25,673 s on the 16 GiB M1 Pro]. The evidence bundle goes under `docs/reports/evidence/<date>-m3-a3-a7/` with the shape of design 0005 section 7.3, plus both TTFT series and the provider log.
