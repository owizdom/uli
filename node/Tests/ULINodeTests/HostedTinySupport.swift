// Fixtures for the hosted-scheduler tests (design 0006 section 10.9.1): a tiny base, a bank, a
// store, an `EngineScheduler(hosting:)` and an `EngineV2` built the way the owned scheduler
// builds its own, with `loopObserver: scheduler.loopObserver`.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import ULINode

enum HostedTiny {
    typealias T = EngineTiny

    final class Rig: @unchecked Sendable {
        let base: BaseModel
        let bank: AdapterBank
        let store: AdapterStore
        let scheduler: EngineScheduler
        let engine: EngineV2
        let directory: URL
        private let closed = Box(false)

        init(
            base: BaseModel, bank: AdapterBank, store: AdapterStore, scheduler: EngineScheduler,
            engine: EngineV2, directory: URL
        ) {
            self.base = base
            self.bank = bank
            self.store = store
            self.scheduler = scheduler
            self.engine = engine
            self.directory = directory
        }

        /// Stops the scheduler, then shuts the engine down (a hosted stop never does), then
        /// removes the directory. Safe to call more than once.
        func close() async {
            let first = closed.update2 { was in
                let r = !was
                was = true
                return r
            }
            guard first else { return }
            await scheduler.stop()
            await engine.shutdown()
            try? FileManager.default.removeItem(at: directory)
        }
    }

    /// Builds the hosted scheduler, builds the engine with its observer, attaches and starts.
    static func makeRig(
        maxAdaptersPerBatch: Int = 4, maxResident: Int = 5, start: Bool = true
    ) throws -> Rig {
        let base = try Tiny.makeBase()
        let bank = try AdapterBank(base: base)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("uli-hosted-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let store = try AdapterStore(
            directory: directory, bank: bank, base: T.identity, maxResident: maxResident)
        var config = T.config()
        config.maxAdaptersPerBatch = maxAdaptersPerBatch
        let scheduler = try EngineScheduler(
            hosting: base, bank: bank, store: store, config: config, gate: T.openGate())
        let engine = try makeEngine(base: base, config: config, observer: scheduler.loopObserver)
        try scheduler.attachEngine(engine)
        if start { scheduler.start() }
        return Rig(
            base: base, bank: bank, store: store, scheduler: scheduler, engine: engine,
            directory: directory)
    }

    /// The same engine `EngineScheduler.init` builds, plus the host's observer.
    static func makeEngine(
        base: BaseModel, config: EngineSchedulerConfig, observer: any CBv2LoopObserver
    ) throws -> EngineV2 {
        let model: any LanguageModel
        let kinds: [CBv2LayerKind]
        let caches: [any CBv2AttendingLayerCache]
        if let m = base.model as? Qwen35TextModel {
            model = m
            kinds = m.cbv2LayerKinds
            caches = m.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) }
        } else {
            throw ULIError.invalidConfig("HostedTiny needs a Qwen35TextModel")
        }
        var scheduling = CBv2SchedulerConfig(
            maxConcurrentRequests: config.maxConcurrentRequests,
            maxBatchedTokensPerStep: 2048,
            prefillChunkSize: config.prefillChunkSize,
            maxWaiting: config.maxWaiting,
            enablePrefixCache: false)
        scheduling.maxPrefillRowsPerStep = 1
        return EngineV2(
            model: CBv2SteppableLanguageModelAdapter(model),
            layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(
                config: .init(bytesCapacity: config.kvBytes, kvDType: .bfloat16)),
            cacheProvider: CBv2LayerCacheBank(caches: caches),
            sampler: CBv2DefaultSampler(),
            detokenizerFactory: CBv2TextDetokenizerFactory(tokenizer: base.tokenizer),
            schedulerConfig: scheduling,
            loopConfig: CBv2EngineLoopConfig(),
            mtpDrafter: nil,
            mtpConfig: CBv2MTPConfig(),
            loopObserver: observer)
    }

    /// Runs `body` on a started rig and always closes it.
    static func withRig<R>(
        maxAdaptersPerBatch: Int = 4, maxResident: Int = 5, _ body: (Rig) async throws -> R
    ) async throws -> R {
        let rig = try makeRig(maxAdaptersPerBatch: maxAdaptersPerBatch, maxResident: maxResident)
        do {
            let result = try await body(rig)
            await rig.close()
            return result
        } catch {
            await rig.close()
            throw error
        }
    }

    // MARK: Adapters

    /// Adapter X of design 0004 section 11.2.
    static func storeX(_ rig: Rig, id: String = "x") throws -> AdapterID {
        try storeAdapter(rig.bank, rig.store, id, seed: 1, bSeed: 11)
    }

    /// Adapter Y of design 0004 section 11.2.
    static func storeY(_ rig: Rig, id: String = "y") throws -> AdapterID {
        try storeAdapter(rig.bank, rig.store, id, seed: 2, bSeed: 12)
    }

    /// Saves a new adapter into the store and drops it from the bank, so it is stored and not
    /// resident.
    @discardableResult
    static func storeAdapter(
        _ bank: AdapterBank, _ store: AdapterStore, _ name: String, seed: UInt64, bSeed: UInt64
    ) throws -> AdapterID {
        try RowFixtures.makeAdapter(bank, id: name, seed: seed, bSeed: bSeed)
        let id = AdapterID(name)
        try store.save(id, config: RowFixtures.config)
        try bank.remove(id)
        return id
    }

    /// A trainer over `Tiny.examples(8)` for an adapter created in the bank (not stored).
    static func makeTrainer(_ rig: Rig, adapter name: String) throws -> Trainer {
        let id = AdapterID(name)
        try rig.bank.create(id, config: T.rank4, seed: 3)
        return try Trainer(
            base: rig.base, bank: rig.bank, adapter: id, examples: Tiny.examples(8),
            config: TrainingConfig(maxTokens: 64, accumulation: 2, seed: 0, epochs: 1000))
    }

    // MARK: Engine requests

    static func wire(_ id: UInt64, prompt i: Int, maxTokens: Int = 8) -> CBv2Request {
        CBv2Request(
            id: CBv2RequestID(id), promptTokens: Tiny.prompt(i),
            sampling: CBv2SamplingParams(temperature: 0, topP: 1),
            maxTokens: maxTokens, stopTokens: [], prefixCacheEnabled: false)
    }

    static func tokens(_ events: AsyncStream<CBv2Event>) async -> [Int] {
        var out: [Int] = []
        for await event in events {
            switch event {
            case let .delta(_, tokens, _): out += tokens
            case .finished: return out
            }
        }
        return out
    }

    /// Tokens of an owned `EngineScheduler` on a fresh tiny base of the same seed: prompt 0 with
    /// adapter X, and prompt 1 with no adapter.
    static func ownedReference() async throws -> (x0: [Int], base1: [Int]) {
        let rig = try T.makeRig(withStore: true)
        defer { try? FileManager.default.removeItem(at: rig.directory) }
        let store = try #require(rig.store)
        let x = try storeAdapter(rig.bank, store, "x", seed: 1, bSeed: 11)
        rig.scheduler.start()
        do {
            let a = try await rig.scheduler.submit(
                T.request(1, prompt: 0, maxTokens: 8, adapter: x)
            ).value().tokens
            let b = try await rig.scheduler.submit(T.request(2, prompt: 1, maxTokens: 8)).value()
                .tokens
            await rig.scheduler.stop()
            return (a, b)
        } catch {
            await rig.scheduler.stop()
            throw error
        }
    }

    // MARK: Checks

    /// True when `body` finishes within `seconds`.
    static func finishes(within seconds: Double, _ body: @escaping @Sendable () async throws -> Void)
        async -> (done: Bool, error: Error?)
    {
        let state = Box<(Bool, Error?)>((false, nil))
        Task {
            do { try await body(); state.value = (true, nil) } catch { state.value = (true, error) }
        }
        _ = await Tiny.waitUntil(timeout: seconds) { state.value.0 }
        return (state.value.0, state.value.1)
    }

    /// Records an issue unless `body` throws a `ULIError` accepted by `match`.
    static func expectThrows(
        _ label: String, match: (ULIError) -> Bool, _ body: () async throws -> Void
    ) async {
        do {
            try await body()
            Issue.record("\(label): expected a throw, got none")
        } catch let error as ULIError {
            #expect(match(error), "\(label): wrong error \(error)")
        } catch {
            Issue.record("\(label): non-ULIError \(error)")
        }
    }
}

extension Box {
    /// Mutates and returns a value under the lock.
    func update2<R>(_ body: (inout T) -> R) -> R {
        var result: R?
        update { result = body(&$0) }
        return result!
    }
}
