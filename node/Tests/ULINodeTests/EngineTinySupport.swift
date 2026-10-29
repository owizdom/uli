// Shared helpers for the EngineV2 driver and gate tests (design 0004 section 11.3, track T7).
//
// Every dependency on a test seam that design 0004 section 11.3 calls "internal" is
// concentrated in `EngineSeam` below, so the implementer of `EngineScheduler` (track F14)
// adds exactly the members listed there and nothing else in the tests needs to change:
//
//   EngineScheduler (internal, reachable through @testable import):
//     var eventLog: [(kind: String, ids: [UInt64])]
//         ordered log; kinds "pieceStart", "pieceEnd", "forwardBegin" (ids = request ids in
//         row order), "forwardEnd", "submit", "firstToken", "finish" (ids = [request id])
//     var testPieceHook: (@Sendable (_ pieceIndex: Int) -> Void)?
//         called on the training thread after "pieceStart" is logged, before the piece runs;
//         pieceIndex counts pieces started since construction, from 1
//     var testIdleEndHook: (@Sendable () -> Void)?
//         called at the end of every idle call, on the engine queue, whether or not it ran work
//     func testForceUntargetedForwards(_ n: Int)
//         makes the node behave as if EngineV2.untargetedForwardCount were n
//     func mtpMetricsSnapshot() -> CBv2MTPMetrics?
//     func usage(of id: UInt64) -> CBv2Usage?
//         the engine's usage record for a finished request id
//   AdapterBank (internal):
//     var hasBinding: Bool    true when a single-adapter binding or a row binding is in place

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import ULINode

final class Box<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: T
    init(_ value: T) { stored = value }
    var value: T {
        get { lock.withLock { stored } }
        set { lock.withLock { stored = newValue } }
    }
    func update(_ body: (inout T) -> Void) { lock.withLock { body(&stored) } }
}

/// A decoded copy of the driver's ordered event log.
struct EngineLog {
    struct Event: Equatable {
        var kind: String
        var ids: [UInt64]
    }
    var events: [Event]

    func indices(_ kind: String) -> [Int] {
        events.indices.filter { events[$0].kind == kind }
    }
    func count(_ kind: String) -> Int { indices(kind).count }
    func first(_ kind: String, id: UInt64, after: Int = -1) -> Int? {
        events.indices.first { $0 > after && events[$0].kind == kind && events[$0].ids.contains(id) }
    }
    func firstIndex(of kind: String, after: Int) -> Int? {
        events.indices.first { $0 > after && events[$0].kind == kind }
    }
}

/// The only place the tests touch driver seams that the stubs do not yet declare.
enum EngineSeam {
    static func log(_ s: EngineScheduler) -> EngineLog {
        EngineLog(events: s.eventLog.map { .init(kind: $0.kind, ids: $0.ids) })
    }
    static func setPieceHook(_ s: EngineScheduler, _ hook: (@Sendable (Int) -> Void)?) {
        s.testPieceHook = hook
    }
    static func setIdleEndHook(_ s: EngineScheduler, _ hook: (@Sendable () -> Void)?) {
        s.testIdleEndHook = hook
    }
    static func forceUntargeted(_ s: EngineScheduler, _ n: Int) { s.testForceUntargetedForwards(n) }
    static func mtpMetricsAreNil(_ s: EngineScheduler) -> Bool { s.mtpMetricsSnapshot() == nil }
    static func prefixCacheHitTokens(_ s: EngineScheduler, id: UInt64) -> Int? {
        s.usage(of: id)?.prefixCacheHitTokens
    }
    static func hasBinding(_ bank: AdapterBank) -> Bool { bank.hasBinding }
}

enum EngineTiny {
    static let rank4 = AdapterConfig(rank: 4)
    static let identity = BaseIdentity(artifact: "tiny", revision: "0", weightHash: "h")

    /// Design 0004 section 11 fixtures: 64 MiB of KV, 16-token prefill chunks. The MLX cache
    /// limit is left untouched so the suites do not change a process global.
    static func config(maxConcurrentRequests: Int = 4) -> EngineSchedulerConfig {
        EngineSchedulerConfig(
            kvBytes: 64 << 20, maxConcurrentRequests: maxConcurrentRequests,
            prefillChunkSize: 16, mlxCacheLimitBytes: nil)
    }

    /// A gate that allows everything: healthy pressure, plenty free, no swap-outs.
    static func openGate() -> TrainingGate {
        TrainingGate(
            now: { ProcessInfo.processInfo.systemUptime },
            read: { .init(mlxActive: 0, mlxLimit: 1 << 40, pressure: 1, freeBytes: 16 << 30, swapouts: 0) })
    }

    final class Rig: @unchecked Sendable {
        let base: BaseModel
        let bank: AdapterBank
        let store: AdapterStore?
        let scheduler: EngineScheduler
        let directory: URL
        init(
            base: BaseModel, bank: AdapterBank, store: AdapterStore?, scheduler: EngineScheduler,
            directory: URL
        ) {
            self.base = base
            self.bank = bank
            self.store = store
            self.scheduler = scheduler
            self.directory = directory
        }
    }

    /// Builds the tiny base, the bank, an optional store and the scheduler. Every step that
    /// the stubs have not implemented throws, which fails the test without a crash.
    static func makeRig(
        withStore: Bool = false, gate: TrainingGate? = nil, config: EngineSchedulerConfig = config()
    ) throws -> Rig {
        let base = try Tiny.makeBase()
        let bank = try AdapterBank(base: base)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("uli-engine-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let store: AdapterStore? =
            withStore ? try AdapterStore(directory: directory, bank: bank, base: identity) : nil
        let scheduler = try EngineScheduler(
            base: base, bank: bank, store: store, config: config, gate: gate ?? openGate())
        return Rig(base: base, bank: bank, store: store, scheduler: scheduler, directory: directory)
    }

    /// Starts the scheduler, runs `body`, and always stops it and removes the directory.
    static func withRig<T>(
        withStore: Bool = false, gate: TrainingGate? = nil, config: EngineSchedulerConfig = config(),
        _ body: (Rig) async throws -> T
    ) async throws -> T {
        let rig = try makeRig(withStore: withStore, gate: gate, config: config)
        defer { try? FileManager.default.removeItem(at: rig.directory) }
        rig.scheduler.start()
        do {
            let result = try await body(rig)
            await rig.scheduler.stop()
            return result
        } catch {
            await rig.scheduler.stop()
            throw error
        }
    }

    static func request(
        _ id: UInt64, prompt i: Int, maxTokens: Int, adapter: AdapterID? = nil,
        stop: Set<Int> = []
    ) -> InferenceRequest {
        InferenceRequest(
            id: id, promptTokens: Tiny.prompt(i), maxTokens: maxTokens, adapter: adapter,
            stopTokens: stop)
    }

    /// A stored adapter: created in the bank, then saved into the store.
    static func addStoredAdapter(_ rig: Rig, _ name: String, seed: UInt64) throws -> AdapterID {
        let id = AdapterID(name)
        try rig.bank.create(id, config: rank4, seed: seed)
        guard let store = rig.store else { throw ULIError.invalidConfig("rig has no store") }
        try store.save(id, config: rank4)
        return id
    }

    /// Design 0004 section 11.3 training: `maxTokens` 64, accumulation 2, seed 0.
    static func makeTrainer(
        _ rig: Rig, adapter name: String, bankSeed: UInt64 = 3, epochs: Int = 1000,
        createAdapter: Bool = true
    ) throws -> Trainer {
        let id = AdapterID(name)
        if createAdapter { try rig.bank.create(id, config: rank4, seed: bankSeed) }
        return try Trainer(
            base: rig.base, bank: rig.bank, adapter: id, examples: Tiny.examples(8),
            config: TrainingConfig(maxTokens: 64, accumulation: 2, seed: 0, epochs: epochs))
    }

    /// Submits every request, then awaits each handle in order.
    static func runAll(_ s: EngineScheduler, _ requests: [InferenceRequest]) async throws
        -> [Completion]
    {
        let handles = requests.map { s.submit($0) }
        var out: [Completion] = []
        for h in handles { out.append(try await h.value()) }
        return out
    }

    static func splitmix(_ state: inout UInt64) -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// Seeded delays in seconds, uniform on [0, maxSeconds).
    static func delays(count: Int, maxSeconds: Double, seed: UInt64) -> [Double] {
        var state = seed
        return (0 ..< count).map { _ in Double(splitmix(&state) % 100_000) / 100_000 * maxSeconds }
    }
}
