// Design 0004 sections 1 to 3: the EngineV2 driver, the loop observer that trains in the
// gaps, per-request adapter rows and the fail-closed paths.
//
// Written from the package's MIT benchmark driver (BenchCBv2Core, `makeV2Engine`) and the
// public EngineV2 API. Nothing here reads or copies Layr-Labs/d-inference.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public struct EngineSchedulerConfig: Sendable {
    public var kvBytes: Int
    public var maxConcurrentRequests: Int
    public var prefillChunkSize: Int
    public var maxWaiting: Int
    public var maxAdaptersPerBatch: Int
    public var trainingHeadroomBytes: Int
    public var mlxCacheLimitBytes: Int?

    public init(
        kvBytes: Int = 768 << 20, maxConcurrentRequests: Int = 4, prefillChunkSize: Int = 512,
        maxWaiting: Int = 64, maxAdaptersPerBatch: Int = 4,
        trainingHeadroomBytes: Int = Scheduler.defaultHeadroomBytes,
        mlxCacheLimitBytes: Int? = 1 << 30
    ) {
        self.kvBytes = kvBytes
        self.maxConcurrentRequests = maxConcurrentRequests
        self.prefillChunkSize = prefillChunkSize
        self.maxWaiting = maxWaiting
        self.maxAdaptersPerBatch = maxAdaptersPerBatch
        self.trainingHeadroomBytes = trainingHeadroomBytes
        self.mlxCacheLimitBytes = mlxCacheLimitBytes
    }
}

public struct EngineStats: Sendable, Equatable {
    public var idleCalls: Int
    public var piecesRun: Int
    public var forwards: Int
    public var maxDistinctAdaptersInForward: Int
    public var untargetedForwards: Int
    public var packedPrefillGroups: Int

    public init(
        idleCalls: Int = 0, piecesRun: Int = 0, forwards: Int = 0,
        maxDistinctAdaptersInForward: Int = 0, untargetedForwards: Int = 0,
        packedPrefillGroups: Int = 0
    ) {
        self.idleCalls = idleCalls
        self.piecesRun = piecesRun
        self.forwards = forwards
        self.maxDistinctAdaptersInForward = maxDistinctAdaptersInForward
        self.untargetedForwards = untargetedForwards
        self.packedPrefillGroups = packedPrefillGroups
    }
}

/// The node's serving loop on EngineV2. Requests go to the engine; one training piece runs per
/// idle call of the engine loop, on uli's own training thread, while the engine queue waits.
public final class EngineScheduler: ServingScheduler, @unchecked Sendable {
    // MARK: Types

    private typealias Outcome = Result<(Completion, String), Error>

    private struct Sink: Sendable {
        let delta: @Sendable ([Int], String) -> Void
        let finish: @Sendable (Outcome) -> Void
    }

    /// One request from `submit` to its end. Fields other than the consumer-only ones are
    /// guarded by the scheduler's lock.
    private final class Record: @unchecked Sendable {
        let request: InferenceRequest
        let enqueued: UInt64
        let sink: Sink
        var failure: Error?
        /// Holds a cap slot (`adapterCounts`).
        var counted = false
        /// Given to EngineV2.
        var handedOver = false
        var acquired = false
        var done = false
        // Consumer task only.
        var tokens: [Int] = []
        var sawStop = false
        var firstToken: UInt64 = 0

        init(request: InferenceRequest, enqueued: UInt64, sink: Sink) {
            self.request = request
            self.enqueued = enqueued
            self.sink = sink
        }
    }

    /// The engine's view of the node. Holds the scheduler weakly: the scheduler owns the engine.
    private final class Observer: CBv2LoopObserver, @unchecked Sendable {
        private let lock = NSLock()
        private weak var owner: EngineScheduler?
        func attach(_ owner: EngineScheduler) { lock.withLock { self.owner = owner } }
        private var current: EngineScheduler? { lock.withLock { owner } }

        func engineDidBecomeIdle() -> Bool { current?.idle() ?? false }
        func targetForwardWillBegin(rows: [CBv2RequestID]) { current?.willBegin(rows) }
        func targetForwardDidEnd() { current?.didEnd() }
    }

    /// One closure queued by `runOnIdle`: `run` executes it and returns the action that resumes
    /// its caller, `fail` resumes the caller with an error without running it.
    fileprivate struct IdleJob {
        let run: @Sendable () -> @Sendable () -> Void
        let fail: @Sendable (Error) -> Void
    }

    private struct HostedBinding {
        var adapter: AdapterID?
        /// Holds an admission, returned at unbind or rebind.
        var holds: Bool
        var failed = false
    }

    /// One `admitHosted` call: first waiting for room, then waiting for a load.
    private final class HostedAdmit: @unchecked Sendable {
        let adapter: AdapterID
        var cont: CheckedContinuation<Void, Error>?
        init(_ adapter: AdapterID) { self.adapter = adapter }
    }

    private final class PieceResult: @unchecked Sendable {
        var report: MicroStepReport?
        var error: Error?
    }

    // MARK: State

    private let base: BaseModel
    private let bank: AdapterBank
    private let store: AdapterStore?
    private let config: EngineSchedulerConfig
    private let gate: TrainingGate
    private var engineRef: EngineV2?
    private let observer: Observer
    private let hosted: Bool
    private var engine: EngineV2? { lock.withLock { engineRef } }

    private let lock = NSLock()
    // Guarded by `lock`.
    private var records: [UInt64: Record] = [:]
    private var waiting: [Record] = []
    /// Counted requests whose adapter waits for a load at the next forward boundary or idle call.
    private var loading: [Record] = []
    private var trainerPinned: AdapterID?
    private var cachedEngineUntargeted = 0
    private var adapterCounts: [AdapterID: Int] = [:]
    private var outstanding = 0
    private var trainer: Trainer?
    private var trainerAdapter: AdapterID?
    private var discards: [Trainer] = []
    private var reports: [MicroStepReport] = []
    private var detachWaiters: [CheckedContinuation<Void, Never>] = []
    private var trainingInFlight = false
    private var started = false
    private var stopRequested = false
    private var stopped = false
    private var adapterRequestsDisabled = false
    private var forcedUntargeted = 0
    private var nextGateCheck = 0.0
    private var currentRows: [UInt64] = []
    private var log: [(kind: String, ids: [UInt64])] = []
    private var usages: [UInt64: CBv2Usage] = [:]
    private var usageOrder: [UInt64] = []
    private var skipCounts: [TrainingGate.Reason: Int] = [:]
    private var idleCallCount = 0
    private var piecesRunCount = 0
    private var forwardCount = 0
    private var widestForward = 0
    private var pieceHook: (@Sendable (Int) -> Void)?
    private var idleEndHook: (@Sendable () -> Void)?
    private var idleThread: Thread?
    private var loadNanos: [UInt64] = []
    private var idleEngineCalls = 0
    /// Closures queued by `runOnIdle`, oldest first.
    private var idleJobs: [IdleJob] = []
    /// Resume actions of closures that ran; they fire when the next idle call has decided what
    /// to run, so a caller resumes after the engine has moved past its closure.
    private var finishedIdleJobs: [@Sendable () -> Void] = []
    /// How each trainer's job ended; the trainer is held so its identity stays unique.
    private var jobEnds: [ObjectIdentifier: (trainer: Trainer, end: JobEnd)] = [:]
    // Hosted mode (guarded by `lock`).
    private var bindings: [UInt64: HostedBinding] = [:]
    /// Pinned admissions no `bindHosted` has consumed yet.
    private var hostedFree: [AdapterID: Int] = [:]
    private var admitWaiters: [HostedAdmit] = []
    private var hostedLoads: [HostedAdmit] = []

    // Training thread handoff.
    private let pieceStart = DispatchSemaphore(value: 0)
    private let pieceDone = DispatchSemaphore(value: 0)
    private var pieceWork: (@Sendable () -> Void)?
    private let threadGroup = DispatchGroup()
    private let drainQueue = DispatchQueue(label: "uli.engine.drain")

    private static let logCap = 500_000
    private static let usageCap = 4096

    // MARK: Construction

    public init(
        base: BaseModel, bank: AdapterBank, store: AdapterStore?,
        config: EngineSchedulerConfig = .init(), gate: TrainingGate
    ) throws {
        guard config.maxAdaptersPerBatch >= 1, config.maxConcurrentRequests >= 1,
            config.prefillChunkSize >= 1, config.kvBytes > 0
        else { throw ULIError.invalidConfig("EngineSchedulerConfig has a non-positive limit") }

        if let store, store.residentLimit < config.maxAdaptersPerBatch + 1 {
            throw ULIError.invalidConfig(
                "store maxResident \(store.residentLimit) is below maxAdaptersPerBatch + 1 (\(config.maxAdaptersPerBatch + 1)): the trainer pins one slot")
        }

        let model: any LanguageModel
        let kinds: [CBv2LayerKind]
        let caches: [any CBv2AttendingLayerCache]
        if let m = base.model as? Qwen35Model {
            model = m
            kinds = m.cbv2LayerKinds
            caches = m.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) }
        } else if let m = base.model as? Qwen35TextModel {
            model = m
            kinds = m.cbv2LayerKinds
            caches = m.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) }
        } else {
            throw ULIError.invalidConfig(
                "EngineScheduler needs a Qwen35Model or Qwen35TextModel, got \(type(of: base.model))")
        }

        var scheduling = CBv2SchedulerConfig(
            maxConcurrentRequests: config.maxConcurrentRequests,
            maxBatchedTokensPerStep: 2048,
            prefillChunkSize: config.prefillChunkSize,
            maxWaiting: config.maxWaiting,
            enablePrefixCache: false)
        scheduling.maxPrefillRowsPerStep = 1

        let observer = Observer()
        self.engineRef = EngineV2(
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
        self.observer = observer
        self.hosted = false
        self.base = base
        self.bank = bank
        self.store = store
        self.config = config
        self.gate = gate
        observer.attach(self)
    }

    // MARK: Hosted mode (design 0006 section 10.8)

    /// Builds no engine. Pass `loopObserver` to the host's EngineV2 initializer, call
    /// `attachEngine(_:)` once, then `start()`. Reads only `maxAdaptersPerBatch` and
    /// `trainingHeadroomBytes` from `config`.
    public init(
        hosting base: BaseModel, bank: AdapterBank, store: AdapterStore,
        config: EngineSchedulerConfig = .init(), gate: TrainingGate
    ) throws {
        guard config.maxAdaptersPerBatch >= 1 else {
            throw ULIError.invalidConfig("maxAdaptersPerBatch must be at least 1")
        }
        if store.residentLimit < config.maxAdaptersPerBatch + 1 {
            throw ULIError.invalidConfig(
                "store maxResident \(store.residentLimit) is below maxAdaptersPerBatch + 1 (\(config.maxAdaptersPerBatch + 1)): the trainer pins one slot")
        }
        let observer = Observer()
        self.observer = observer
        self.hosted = true
        self.base = base
        self.bank = bank
        self.store = store
        self.config = config
        self.gate = gate
        observer.attach(self)
    }

    public var isHosted: Bool { hosted }

    /// The observer this scheduler answers through, in both modes.
    public var loopObserver: any CBv2LoopObserver { observer }

    /// Hosted only, once; otherwise ULIError.invalidConfig.
    public func attachEngine(_ engine: EngineV2) throws {
        guard hosted else {
            throw ULIError.invalidConfig("attachEngine is for a scheduler built with init(hosting:)")
        }
        try lock.withLock {
            guard engineRef == nil else { throw ULIError.invalidConfig("an engine is already attached") }
            engineRef = engine
        }
    }

    /// Validates, waits for room under `maxAdaptersPerBatch`, loads at the next idle call or
    /// forward boundary if needed, and pins. Consumed by one `bindHosted` naming the adapter,
    /// or returned by `releaseHosted`.
    public func admitHosted(_ adapter: AdapterID) async throws {
        guard hosted, let store else {
            throw ULIError.invalidConfig("admitHosted needs a scheduler built with init(hosting:)")
        }
        if effectiveUntargeted() > 0 { failAdapterRequestsClosed() }
        try lock.withLock {
            if stopRequested { throw ULIError.stopped }
            if adapterRequestsDisabled { throw ULIError.adapterRowMismatch }
            if adapter == trainerAdapter { throw ULIError.adapterNotServable(adapter) }
            _ = try AdapterStore.validate(adapter.raw)
            if !store.storedIDs.contains(adapter) { throw ULIError.unknownAdapter(adapter) }
        }
        let ticket = HostedAdmit(adapter)
        // Room under the batch cap; the slot is counted when this returns.
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
            lock.lock()
            if stopRequested {
                lock.unlock()
                c.resume(throwing: ULIError.stopped)
            } else if fitsAdapter(adapter) {
                adapterCounts[adapter, default: 0] += 1
                lock.unlock()
                c.resume()
            } else {
                ticket.cont = c
                admitWaiters.append(ticket)
                lock.unlock()
            }
        }
        do {
            if !store.pinIfResident(adapter) {
                if lock.withLock({ !started }) {
                    try store.acquire(adapter)
                } else {
                    // Loaded by the training thread at an idle call or forward boundary, which
                    // also records the free admission.
                    try await withCheckedThrowingContinuation { (c: CheckedContinuation<Void, Error>) in
                        lock.lock()
                        if stopRequested {
                            lock.unlock()
                            c.resume(throwing: ULIError.stopped)
                        } else {
                            ticket.cont = c
                            hostedLoads.append(ticket)
                            lock.unlock()
                        }
                    }
                    return
                }
            }
            let stoppedNow = lock.withLock { () -> Bool in
                if stopRequested { return true }
                hostedFree[adapter, default: 0] += 1
                return false
            }
            if stoppedNow {
                store.release(adapter)
                throw ULIError.stopped
            }
        } catch {
            dropAdmission(adapter, pinned: false)
            throw error
        }
    }

    public func releaseHosted(_ adapter: AdapterID) {
        let had = lock.withLock { () -> Bool in
            guard let n = hostedFree[adapter], n > 0 else { return false }
            hostedFree[adapter] = n > 1 ? n - 1 : nil
            return true
        }
        if had { dropAdmission(adapter, pinned: true) }
    }

    /// Every request the host submits to the engine, before its submit. Rebinding a bound id
    /// replaces its binding and returns the old binding's admission.
    public func bindHosted(_ id: CBv2RequestID, adapter: AdapterID?) {
        let returned: AdapterID? = lock.withLock {
            var holds = false
            if let adapter, let n = hostedFree[adapter], n > 0 {
                hostedFree[adapter] = n > 1 ? n - 1 : nil
                holds = true
            }
            let old = bindings.updateValue(
                HostedBinding(adapter: adapter, holds: holds), forKey: id.raw)
            if old == nil { outstanding += 1 }
            logLocked("bind", [id.raw])
            return old?.holds == true ? old?.adapter : nil
        }
        if let returned { dropAdmission(returned, pinned: true) }
    }

    /// The host dropped the request: removes its binding and returns its admission.
    /// Unknown ids do nothing.
    public func unbindHosted(_ id: CBv2RequestID) {
        let returned: AdapterID? = lock.withLock {
            guard let old = bindings.removeValue(forKey: id.raw) else { return nil }
            outstanding -= 1
            logLocked("unbind", [id.raw])
            return old.holds ? old.adapter : nil
        }
        if let returned { dropAdmission(returned, pinned: true) }
    }

    private func fitsAdapter(_ adapter: AdapterID) -> Bool {
        adapterCounts[adapter, default: 0] > 0 || adapterCounts.count < config.maxAdaptersPerBatch
    }

    /// Gives back one admission's cap slot and, when it holds a pin, the pin; then lets waiting
    /// admits in.
    private func dropAdmission(_ adapter: AdapterID, pinned: Bool) {
        lock.withLock {
            if let n = adapterCounts[adapter] { adapterCounts[adapter] = n > 1 ? n - 1 : nil }
        }
        if pinned { store?.release(adapter) }
        drainAdmitWaiters()
    }

    private func drainAdmitWaiters() {
        while true {
            lock.lock()
            guard !stopRequested,
                let index = admitWaiters.firstIndex(where: { fitsAdapter($0.adapter) })
            else {
                lock.unlock()
                return
            }
            let ticket = admitWaiters.remove(at: index)
            adapterCounts[ticket.adapter, default: 0] += 1
            let c = ticket.cont
            ticket.cont = nil
            lock.unlock()
            c?.resume()
        }
    }

    /// Marks a bound request failed and has the engine drop it at its next step boundary.
    private func failBinding(_ id: UInt64) {
        let marked = lock.withLock { () -> Bool in
            guard var b = bindings[id], !b.failed else { return false }
            b.failed = true
            bindings[id] = b
            return true
        }
        if marked { cancelAtEngine(id) }
    }

    // MARK: ServingScheduler

    public func start() {
        lock.lock()
        if started || stopRequested { lock.unlock(); return }
        started = true
        lock.unlock()
        if !hosted, let limit = config.mlxCacheLimitBytes { Memory.cacheLimit = limit }
        (base.model as Module).train(false)
        threadGroup.enter()
        let thread = Thread { [self] in
            trainingLoop()
            threadGroup.leave()
        }
        thread.name = "uli.engine.train"
        thread.stackSize = 16 << 20
        thread.start()
    }

    public func stop() async {
        lock.withLock { stopRequested = true }
        if !hosted { await engine?.shutdown() }
        let (all, wasStarted, queued) = lock.withLock { () -> ([Record], Bool, [IdleJob]) in
            stopped = true
            defer { idleJobs = [] }
            return (Array(records.values), started, idleJobs)
        }
        for job in queued { job.fail(ULIError.stopped) }
        if hosted { dropHostedState() }
        resumeFinishedIdleJobs()
        for rec in all { complete(rec, .failure(ULIError.stopped)) }
        if wasStarted {
            lock.withLock { pieceWork = nil }
            pieceStart.signal()
            await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                threadGroup.notify(queue: .global()) { c.resume() }
            }
        }
        // The engine is shut down, so whatever the training thread left suspended is dropped
        // here and every `detachJobAndWait` caller wakes.
        let (dropped, waiters) = lock.withLock { () -> ([Trainer], [CheckedContinuation<Void, Never>]) in
            let dropped = discards + (trainer.map { [$0] } ?? [])
            discards = []
            trainer = nil
            trainerAdapter = nil
            let waiters = detachWaiters
            detachWaiters = []
            return (dropped, waiters)
        }
        releaseTrainerPin()
        for t in dropped { t.discardSuspended() }
        for w in waiters { w.resume() }
    }

    /// Hosted stop: fails waiting admits, drops bindings and pins.
    private func dropHostedState() {
        let (tickets, pins) = lock.withLock { () -> ([HostedAdmit], [AdapterID]) in
            var pins: [AdapterID] = []
            for (adapter, n) in hostedFree { pins += Array(repeating: adapter, count: n) }
            for b in bindings.values where b.holds { if let a = b.adapter { pins.append(a) } }
            let tickets = admitWaiters + hostedLoads
            admitWaiters = []
            hostedLoads = []
            hostedFree = [:]
            bindings = [:]
            adapterCounts = [:]
            outstanding = 0
            return (tickets, pins)
        }
        for ticket in tickets {
            let c = lock.withLock { () -> CheckedContinuation<Void, Error>? in
                defer { ticket.cont = nil }
                return ticket.cont
            }
            c?.resume(throwing: ULIError.stopped)
        }
        for adapter in pins { store?.release(adapter) }
    }

    public func submit(_ request: InferenceRequest) -> CompletionHandle {
        let handle = CompletionHandle()
        let sink = Sink(
            delta: { _, _ in },
            finish: { outcome in
                switch outcome {
                case .success(let (completion, _)): handle.fulfil(.success(completion))
                case .failure(let error): handle.fulfil(.failure(error))
                }
            })
        enqueue(request, sink)
        return handle
    }

    public func attach(_ trainer: Trainer) {
        let adapter = Self.adapterID(of: trainer)
        // The trainer's adapter stays resident while it trains: pin it if the store holds it.
        let pinned: AdapterID? = adapter.flatMap { store?.pinIfResident($0) == true ? $0 : nil }
        lock.lock()
        if let old = self.trainer, old !== trainer { discards.append(old) }
        self.trainer = trainer
        trainerAdapter = adapter
        let old = trainerPinned
        trainerPinned = pinned
        lock.unlock()
        if let old { store?.release(old) }
    }

    public func detachJob() {
        lock.lock()
        if let old = trainer { discards.append(old); recordDetach(old) }
        trainer = nil
        trainerAdapter = nil
        lock.unlock()
        releaseTrainerPin()
    }

    public func detachJobAndWait() async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            lock.lock()
            if let old = trainer { discards.append(old); recordDetach(old) }
            trainer = nil
            trainerAdapter = nil
            let pinned = trainerPinned
            trainerPinned = nil
            if let pinned { store?.release(pinned) }
            if !started || stopped {
                // No engine thread can touch the trainer: drop its micro-step here.
                let dropped = discards
                discards = []
                lock.unlock()
                for t in dropped { t.discardSuspended() }
                c.resume()
            } else if trainingInFlight || !discards.isEmpty {
                // The next idle call or forward, or the end of the piece, drops the micro-step.
                detachWaiters.append(c)
                lock.unlock()
            } else {
                lock.unlock()
                c.resume()
            }
        }
    }

    public var microStepReports: [MicroStepReport] { lock.withLock { reports } }

    /// Idle calls the gate refused because of MLX memory headroom.
    public var memorySkips: Int { lock.withLock { skipCounts[.mlxHeadroom, default: 0] } }

    // MARK: Streaming and control

    public func stream(_ request: InferenceRequest) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let id = request.id
            let sink = Sink(
                delta: { tokens, text in continuation.yield(.delta(tokens: tokens, text: text)) },
                finish: { outcome in
                    switch outcome {
                    case .success(let (completion, reason)):
                        continuation.yield(.finished(completion, reason: reason))
                        continuation.finish()
                    case .failure(let error):
                        continuation.finish(throwing: error)
                    }
                })
            continuation.onTermination = { [weak self] termination in
                if case .cancelled = termination { self?.cancel(id) }
            }
            enqueue(request, sink)
        }
    }

    /// Cancels a live request at the engine's next step boundary; its handle fails with
    /// `ULIError.cancelled`. A request still waiting in uli's own queue fails at once.
    public func cancel(_ id: UInt64) {
        if hosted {
            if lock.withLock({ bindings[id] != nil }) { cancelAtEngine(id) }
            return
        }
        lock.lock()
        guard let rec = records[id], !rec.done else { lock.unlock(); return }
        if rec.failure == nil { rec.failure = ULIError.cancelled }
        let queued = !rec.handedOver
        lock.unlock()
        if queued {
            complete(rec, .failure(ULIError.cancelled))
        } else {
            cancelAtEngine(id)
        }
    }

    public var gateSkips: [TrainingGate.Reason: Int] { lock.withLock { skipCounts } }

    public var stats: EngineStats {
        let untargeted = effectiveUntargeted()
        let packed = engine?.packedPrefillActivity().groupsExecuted ?? 0
        return lock.withLock {
            EngineStats(
                idleCalls: idleCallCount, piecesRun: piecesRunCount, forwards: forwardCount,
                maxDistinctAdaptersInForward: widestForward, untargetedForwards: untargeted,
                packedPrefillGroups: packed)
        }
    }

    // MARK: Internal test seams (design 0004 section 11.3)

    var eventLog: [(kind: String, ids: [UInt64])] { lock.withLock { log } }

    var testPieceHook: (@Sendable (Int) -> Void)? {
        get { lock.withLock { pieceHook } }
        set { lock.withLock { pieceHook = newValue } }
    }

    var testIdleEndHook: (@Sendable () -> Void)? {
        get { lock.withLock { idleEndHook } }
        set { lock.withLock { idleEndHook = newValue } }
    }

    /// Makes the node behave as if `EngineV2.untargetedForwardCount` were at least `n`.
    func testForceUntargetedForwards(_ n: Int) { lock.withLock { forcedUntargeted = n } }

    func mtpMetricsSnapshot() -> CBv2MTPMetrics? { engine?.mtpMetricsSnapshot() }

    func usage(of id: UInt64) -> CBv2Usage? { lock.withLock { usages[id] } }

    // MARK: Submission

    private func effectiveUntargeted() -> Int {
        noteEngineCall()
        let engineCount = engine?.untargetedForwardCount ?? 0
        return lock.withLock {
            cachedEngineUntargeted = max(cachedEngineUntargeted, engineCount)
            return max(cachedEngineUntargeted, forcedUntargeted)
        }
    }

    /// The idle call's view: the node's own readings only, no EngineV2 call.
    private func idleUntargeted() -> Int {
        lock.withLock { max(cachedEngineUntargeted, forcedUntargeted) }
    }

    /// Counts an EngineV2 call made from inside an idle call (design 0004 section 2.5 forbids it).
    private func noteEngineCall() {
        lock.withLock { if idleThread == Thread.current { idleEngineCalls += 1 } }
    }

    /// Test seam: how long each queued adapter load took, in nanoseconds.
    var loadDurationsNanos: [UInt64] { lock.withLock { loadNanos } }

    /// Test seam: EngineV2 calls made inside idle calls since construction.
    var engineCallsInIdle: Int { lock.withLock { idleEngineCalls } }

    private static func adapterID(of trainer: Trainer) -> AdapterID? {
        trainer.adapterID
    }

    private func logLocked(_ kind: String, _ ids: [UInt64] = []) {
        log.append((kind: kind, ids: ids))
        if log.count > Self.logCap { log.removeFirst(Self.logCap / 5) }
    }

    private func fits(_ rec: Record) -> Bool {
        guard let adapter = rec.request.adapter else { return true }
        return adapterCounts[adapter, default: 0] > 0
            || adapterCounts.count < config.maxAdaptersPerBatch
    }

    private func register(_ rec: Record) {
        rec.counted = true
        if let adapter = rec.request.adapter { adapterCounts[adapter, default: 0] += 1 }
    }

    private func enqueue(_ request: InferenceRequest, _ sink: Sink) {
        if hosted {
            sink.finish(.failure(ULIError.invalidConfig("a hosted scheduler does not accept submit; the host submits to the engine")))
            return
        }
        let rec = Record(
            request: request, enqueued: DispatchTime.now().uptimeNanoseconds, sink: sink)
        if request.adapter != nil, effectiveUntargeted() > 0 { failAdapterRequestsClosed() }

        lock.lock()
        let refusal: Error? = {
            if stopRequested { return ULIError.stopped }
            if records[request.id] != nil {
                return ULIError.engineRefused("request id \(request.id) is already live")
            }
            guard let adapter = request.adapter else { return nil }
            if adapterRequestsDisabled { return ULIError.adapterRowMismatch }
            if adapter == trainerAdapter { return ULIError.adapterNotServable(adapter) }
            if let store {
                do { _ = try AdapterStore.validate(adapter.raw) } catch { return error }
                if !store.storedIDs.contains(adapter) { return ULIError.unknownAdapter(adapter) }
            } else if !bank.adapterIDs.contains(adapter) {
                return ULIError.unknownAdapter(adapter)
            }
            return nil
        }()
        if let refusal {
            lock.unlock()
            sink.finish(.failure(refusal))
            return
        }
        records[request.id] = rec
        outstanding += 1
        logLocked("submit", [request.id])
        let now = fits(rec)
        if now { register(rec) } else { waiting.append(rec) }
        lock.unlock()
        if now { admit(rec) }
    }

    /// Pins the request's adapter and hands it to the engine (design 0004 sections 1.4 and 3.5).
    /// A resident adapter is pinned here. A non-resident one is loaded before the engine starts,
    /// on the caller's thread, or else queued for the next forward boundary or idle call, which
    /// loads it on the training thread (amendment 4). Loading never runs on the engine queue.
    private func admit(_ rec: Record) {
        guard let adapter = rec.request.adapter, let store else {
            handOver(rec)
            return
        }
        if store.pinIfResident(adapter) {
            if markAcquired(rec) { handOver(rec) }
            return
        }
        lock.lock()
        let quiet = !started && !records.values.contains { $0 !== rec && $0.handedOver && !$0.done }
        if !quiet { loading.append(rec) }
        lock.unlock()
        guard quiet else { return }
        do {
            lock.withLock { logLocked("adapterLoad", [rec.request.id]) }
            try store.acquire(adapter)
            if markAcquired(rec) { handOver(rec) }
        } catch {
            complete(rec, .failure(error))
        }
    }

    /// Records a pin the store holds for `rec`. A request that already ended gives it back.
    private func markAcquired(_ rec: Record) -> Bool {
        let ended = lock.withLock { () -> Bool in
            if rec.done { return true }
            rec.acquired = true
            return false
        }
        if ended, let adapter = rec.request.adapter { store?.release(adapter) }
        return !ended
    }

    /// Cancels at the engine, off the idle call: the idle call may not use EngineV2 (section 2.5).
    private func cancelAtEngine(_ id: UInt64) {
        let inIdle = lock.withLock { idleThread == Thread.current }
        if inIdle {
            drainQueue.async { [self] in engine?.cancel(CBv2RequestID(id)) }
        } else {
            noteEngineCall()
            engine?.cancel(CBv2RequestID(id))
        }
    }

    /// Gives a registered request to EngineV2, or ends it when it asks for no tokens.
    private func handOver(_ rec: Record) {
        let request = rec.request
        if lock.withLock({ rec.done }) { return }
        if request.maxTokens <= 0 {
            let now = DispatchTime.now().uptimeNanoseconds
            complete(
                rec,
                .success(
                    (
                        Completion(
                            tokens: [], enqueuedNanos: rec.enqueued, firstTokenNanos: now,
                            finishedNanos: now), "length"
                    )))
            return
        }
        let wire = CBv2Request(
            id: CBv2RequestID(request.id), promptTokens: request.promptTokens,
            sampling: CBv2SamplingParams(temperature: request.temperature, topP: request.topP),
            maxTokens: request.maxTokens, stopTokens: request.stopTokens,
            prefixCacheEnabled: false)
        guard let engine else {
            complete(rec, .failure(ULIError.invalidConfig("no engine attached")))
            return
        }
        do {
            lock.withLock { rec.handedOver = true }
            let events = try engine.submit(wire)
            Task.detached { [self] in await consume(rec, events) }
            // Failed or ended while it was being handed over: have the engine drop it.
            if lock.withLock({ rec.done || rec.failure != nil }) { cancelAtEngine(request.id) }
        } catch {
            complete(rec, .failure(ULIError.engineRefused("\(error)")))
        }
    }

    private func consume(_ rec: Record, _ events: AsyncStream<CBv2Event>) async {
        let id = rec.request.id
        for await event in events {
            switch event {
            case let .delta(text, tokens, _):
                var kept: [Int] = []
                if !rec.sawStop {
                    for token in tokens {
                        if rec.request.stopTokens.contains(token) {
                            rec.sawStop = true
                            break
                        }
                        kept.append(token)
                    }
                }
                if !tokens.isEmpty, rec.firstToken == 0 {
                    rec.firstToken = DispatchTime.now().uptimeNanoseconds
                    lock.withLock { logLocked("firstToken", [id]) }
                }
                rec.tokens += kept
                if !kept.isEmpty || !text.isEmpty, lock.withLock({ rec.failure == nil && !rec.done }) {
                    rec.sink.delta(kept, text)
                }
            case let .finished(reason, usage):
                lock.withLock {
                    usages[id] = usage
                    usageOrder.append(id)
                    if usageOrder.count > Self.usageCap {
                        usages[usageOrder.removeFirst()] = nil
                    }
                }
                let now = DispatchTime.now().uptimeNanoseconds
                let completion = Completion(
                    tokens: rec.tokens, enqueuedNanos: rec.enqueued,
                    firstTokenNanos: rec.firstToken == 0 ? now : rec.firstToken,
                    finishedNanos: now)
                switch reason {
                case .stop: complete(rec, .success((completion, "stop")))
                case .length: complete(rec, .success((completion, "length")))
                case .cancelled: complete(rec, .failure(ULIError.cancelled))
                case .error(let message): complete(rec, .failure(ULIError.engineRefused(message)))
                case .terminal(_, let message):
                    complete(rec, .failure(ULIError.engineRefused(message)))
                }
                return
            }
        }
        complete(rec, .failure(ULIError.engineRefused("the engine ended the stream early")))
    }

    /// Ends a request once. A recorded failure wins over the engine's outcome, and a stopped
    /// node reports `stopped` for anything the shutdown cut short.
    private func complete(_ rec: Record, _ outcome: Outcome) {
        lock.lock()
        if rec.done { lock.unlock(); return }
        rec.done = true
        records[rec.request.id] = nil
        waiting.removeAll { $0 === rec }
        loading.removeAll { $0 === rec }
        outstanding -= 1
        logLocked("finish", [rec.request.id])
        if rec.counted, let adapter = rec.request.adapter {
            let left = adapterCounts[adapter, default: 1] - 1
            adapterCounts[adapter] = left > 0 ? left : nil
        }
        let release = rec.acquired
        var final = outcome
        if let failure = rec.failure {
            final = .failure(failure)
        } else if case .failure = outcome, stopRequested {
            final = .failure(ULIError.stopped)
        }
        lock.unlock()
        if release, let adapter = rec.request.adapter { store?.release(adapter) }
        rec.sink.finish(final)
        drainQueue.async { [self] in drainWaiting() }
    }

    /// Hands queued requests to the engine, oldest first, while their adapters fit the cap.
    private func drainWaiting() {
        while true {
            lock.lock()
            guard !stopRequested, let index = waiting.firstIndex(where: fits) else {
                lock.unlock()
                return
            }
            let rec = waiting.remove(at: index)
            register(rec)
            lock.unlock()
            admit(rec)
        }
    }

    // MARK: Failing closed (section 3.6)

    /// Marks a request failed and asks the engine to drop it at the next step boundary.
    private func fail(_ rec: Record, _ error: Error) {
        lock.lock()
        if rec.done { lock.unlock(); return }
        if rec.failure == nil { rec.failure = error }
        let queued = !rec.handedOver
        lock.unlock()
        if queued {
            complete(rec, .failure(error))
        } else {
            cancelAtEngine(rec.request.id)
        }
    }

    /// After an unbracketed forward the node serves no adapter request until restart.
    private func failAdapterRequestsClosed() {
        lock.lock()
        adapterRequestsDisabled = true
        let victims = records.values.filter { $0.request.adapter != nil && !$0.done }
        let boundVictims = bindings.filter { $0.value.adapter != nil && !$0.value.failed }.map(\.key)
        lock.unlock()
        for rec in victims { fail(rec, ULIError.adapterRowMismatch) }
        for id in boundVictims { failBinding(id) }
    }

    // MARK: Observer: forwards

    fileprivate func willBegin(_ rows: [CBv2RequestID]) {
        processDiscards()
        let ids = rows.map(\.raw)
        if effectiveUntargeted() > 0, !lock.withLock({ adapterRequestsDisabled }) {
            failAdapterRequestsClosed()
        }
        lock.lock()
        forwardCount += 1
        currentRows = ids
        logLocked("forwardBegin", ids)
        let found = ids.map { records[$0] }
        let boundAdapters: [AdapterID?] = hosted
            ? ids.map { id in bindings[id].flatMap { $0.failed ? nil : $0.adapter } } : []
        lock.unlock()

        var adapters: [AdapterID?] = boundAdapters
        for rec in found where !hosted {
            guard let rec, let adapter = rec.request.adapter,
                lock.withLock({ rec.failure == nil })
            else {
                adapters.append(nil)
                continue
            }
            adapters.append(adapter)
        }

        let distinct = Set(adapters.compactMap { $0 }).count
        lock.withLock { widestForward = max(widestForward, distinct) }
        guard distinct > 0 else { return }
        do {
            try bank.bindRows(adapters)
        } catch {
            for (index, adapter) in adapters.enumerated() where adapter != nil {
                if hosted { failBinding(ids[index]) } else if let rec = found[index] { fail(rec, error) }
            }
        }
    }

    fileprivate func didEnd() {
        let faulted = bank.takeRowFault()
        bank.clearRows()
        lock.lock()
        let rows = currentRows
        currentRows = []
        logLocked("forwardEnd", rows)
        let victims =
            faulted
            ? rows.compactMap { records[$0] }.filter { $0.request.adapter != nil } : []
        let boundVictims = faulted ? rows.filter { bindings[$0]?.adapter != nil } : []
        lock.unlock()
        for rec in victims { fail(rec, ULIError.adapterRowMismatch) }
        for id in boundVictims { failBinding(id) }
        // Design 0004 amendment 4: a pending adapter load runs here, at the forward boundary,
        // on the training thread while the engine queue waits. One load per boundary, so a
        // continuously busy engine cannot starve it.
        _ = loadOne()
    }

    // MARK: Observer: idle

    fileprivate func idle() -> Bool {
        lock.withLock { idleThread = Thread.current }
        defer { lock.withLock { idleThread = nil } }
        let ranWork = idleBody()
        let hook = lock.withLock { idleEndHook }
        hook?()
        return ranWork
    }

    /// Runs at most one training piece. Refuses, without running anything, when the node is
    /// stopping, has no unfinished trainer, has any outstanding request, or the gate says no.
    private func idleBody() -> Bool {
        let ran = idleStep()
        resumeFinishedIdleJobs()
        return ran
    }

    private func resumeFinishedIdleJobs() {
        let resumes = lock.withLock { () -> [@Sendable () -> Void] in
            defer { finishedIdleJobs = [] }
            return finishedIdleJobs
        }
        for resume in resumes { resume() }
    }

    private func idleStep() -> Bool {
        processDiscards()
        if idleUntargeted() > 0, !lock.withLock({ adapterRequestsDisabled }) {
            failAdapterRequestsClosed()
        }
        if loadOne() { return true }
        if runIdleJob() { return true }
        lock.lock()
        guard started, !stopRequested, let t = trainer, !t.isFinished else {
            lock.unlock()
            return false
        }
        idleCallCount += 1
        if outstanding > 0 || ProcessInfo.processInfo.systemUptime < nextGateCheck {
            lock.unlock()
            return false
        }
        lock.unlock()

        let reason = gate.check()

        lock.lock()
        if let reason {
            skipCounts[reason, default: 0] += 1
            nextGateCheck = ProcessInfo.processInfo.systemUptime + 0.05
            lock.unlock()
            return false
        }
        guard !stopRequested, outstanding == 0, trainer === t else {
            lock.unlock()
            return false
        }
        trainingInFlight = true
        piecesRunCount += 1
        let index = piecesRunCount
        logLocked("pieceStart")
        let hook = pieceHook
        lock.unlock()
        resumeFinishedIdleJobs()

        let result = PieceResult()
        nonisolated(unsafe) let model = base.model as Module
        runOnTrainingThread {
            hook?(index)
            do {
                result.report = try t.advance(shouldYield: { true })
            } catch {
                result.error = error
            }
            model.train(false)
        }

        lock.lock()
        trainingInFlight = false
        logLocked("pieceEnd")
        if let report = result.report { reports.append(report) }
        if result.error != nil {
            // `jobFinished` or a failed step: either way this job is done.
            if trainer === t {
                trainer = nil
                trainerAdapter = nil
            }
            discards.append(t)
        }
        let jobEnded = result.error != nil || t.isFinished
        if let error = result.error {
            let end: JobEnd =
                if case ULIError.jobFinished = error { .finished }
                else { .failed("adapter \(t.adapterID): \(error)") }
            jobEnds[ObjectIdentifier(t)] = (t, end)
        } else if t.isFinished {
            jobEnds[ObjectIdentifier(t)] = (t, .finished)
        }
        lock.unlock()
        if jobEnded { releaseTrainerPin(ifTrainer: t) }
        processDiscards()
        return true
    }

    /// Runs the oldest `runOnIdle` closure on the training thread when the node is started, not
    /// stopping and has no outstanding request. True when it ran one.
    private func runIdleJob() -> Bool {
        lock.lock()
        guard started, !stopRequested, outstanding == 0, !idleJobs.isEmpty else {
            lock.unlock()
            return false
        }
        let job = idleJobs.removeFirst()
        lock.unlock()
        nonisolated(unsafe) var resume: (@Sendable () -> Void)?
        runOnTrainingThread { resume = job.run() }
        if let resume { lock.withLock { finishedIdleJobs.append(resume) } }
        return true
    }

    /// Loads one queued adapter on the training thread, then lets the drain queue hand its
    /// request to the engine (the idle call may not call EngineV2). True when it ran work.
    private func loadOne() -> Bool {
        lock.lock()
        if started, !stopRequested, !hostedLoads.isEmpty, let store {
            let ticket = hostedLoads.removeFirst()
            logLocked("adapterLoad")
            lock.unlock()
            nonisolated(unsafe) var failure: Error?
            let began = DispatchTime.now().uptimeNanoseconds
            runOnTrainingThread {
                do { try store.acquire(ticket.adapter) } catch { failure = error }
            }
            lock.withLock { loadNanos.append(DispatchTime.now().uptimeNanoseconds - began) }
            finishHostedLoad(ticket, failure, store)
            return true
        }
        guard started, !stopRequested, let rec = loading.first(where: { !$0.done }),
            let adapter = rec.request.adapter, let store
        else {
            lock.unlock()
            return false
        }
        loading.removeAll { $0 === rec }
        logLocked("adapterLoad", [rec.request.id])
        lock.unlock()
        nonisolated(unsafe) var failure: Error?
        let began = DispatchTime.now().uptimeNanoseconds
        runOnTrainingThread {
            do { try store.acquire(adapter) } catch { failure = error }
        }
        lock.withLock { loadNanos.append(DispatchTime.now().uptimeNanoseconds - began) }
        if let failure {
            complete(rec, .failure(failure))
        } else if markAcquired(rec) {
            drainQueue.async { [self] in handOver(rec) }
        }
        return true
    }

    private func finishHostedLoad(_ ticket: HostedAdmit, _ failure: Error?, _ store: AdapterStore) {
        let (c, outcome) = lock.withLock { () -> (CheckedContinuation<Void, Error>?, Error?) in
            defer { ticket.cont = nil }
            if let failure { return (ticket.cont, failure) }
            if stopRequested { return (ticket.cont, ULIError.stopped) }
            hostedFree[ticket.adapter, default: 0] += 1
            return (ticket.cont, nil)
        }
        if let outcome {
            if failure == nil { store.release(ticket.adapter) }
            c?.resume(throwing: outcome)
        } else {
            c?.resume()
        }
    }

    /// Gives back the pin held on the attached trainer's adapter.
    private func releaseTrainerPin(ifTrainer t: Trainer? = nil) {
        let adapter: AdapterID? = lock.withLock {
            if let t, let current = trainer, current !== t { return nil }
            defer { trainerPinned = nil }
            return trainerPinned
        }
        if let adapter { store?.release(adapter) }
    }

    /// Drops the suspended micro-steps of detached or replaced trainers, then wakes
    /// `detachJobAndWait` callers. Runs on the engine queue or just after a piece.
    private func processDiscards() {
        lock.lock()
        if discards.isEmpty, detachWaiters.isEmpty { lock.unlock(); return }
        let dropped = discards
        discards = []
        lock.unlock()
        for t in dropped { t.discardSuspended() }
        lock.lock()
        let waiters = trainingInFlight || !discards.isEmpty ? [] : detachWaiters
        if !waiters.isEmpty { detachWaiters = [] }
        lock.unlock()
        for w in waiters { w.resume() }
    }

    fileprivate func enqueueIdle(_ job: IdleJob) -> Bool {
        lock.withLock {
            guard !stopRequested, !stopped else { return false }
            idleJobs.append(job)
            return true
        }
    }

    fileprivate func lockedOutstanding() -> Int {
        lock.withLock { outstanding + admitWaiters.count + hostedLoads.count }
    }

    /// Records how a trainer detached from the job ended; the caller holds `lock`.
    private func recordDetach(_ t: Trainer) {
        if jobEnds[ObjectIdentifier(t)] == nil {
            jobEnds[ObjectIdentifier(t)] = (t, t.isFinished ? .finished : .failed("detached"))
        }
    }

    fileprivate func recordedEnd(of t: Trainer) -> JobEnd? {
        lock.withLock {
            if let recorded = jobEnds[ObjectIdentifier(t)] { return recorded.end }
            return trainer === t && t.isFinished ? .finished : nil
        }
    }

    // MARK: Training thread

    private func runOnTrainingThread(_ work: @escaping @Sendable () -> Void) {
        lock.withLock { pieceWork = work }
        pieceStart.signal()
        pieceDone.wait()
    }

    private func trainingLoop() {
        while true {
            pieceStart.wait()
            guard let work = lock.withLock({ pieceWork }) else { return }
            work()
            lock.withLock { pieceWork = nil }
            pieceDone.signal()
        }
    }
}

// MARK: - Jobs on the training thread (design 0005 section 8)

/// How a trainer's job ended on the scheduler.
public enum JobEnd: Sendable, Equatable { case finished, failed(String) }

extension EngineScheduler {
    /// Runs `body` on the training thread at an idle call and returns its value or rethrows its
    /// error. The call comes after any adapter load and before a training piece, with no request
    /// outstanding, so the closure never overlaps a forward or a piece. Fails with
    /// `ULIError.stopped` when the scheduler stops first.
    public func runOnIdle<T: Sendable>(_ body: @escaping @Sendable () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<T, Error>) in
            let job = IdleJob(
                run: {
                    do {
                        let value = try body()
                        return { c.resume(returning: value) }
                    } catch {
                        return { c.resume(throwing: error) }
                    }
                },
                fail: { c.resume(throwing: $0) })
            if !enqueueIdle(job) { job.fail(ULIError.stopped) }
        }
    }

    /// Requests outstanding plus waiting.
    public var queueDepth: Int { lockedOutstanding() }

    /// Nil while the trainer is attached and unfinished.
    public func jobEnd(of trainer: Trainer) -> JobEnd? { recordedEnd(of: trainer) }
}
