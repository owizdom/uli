// Track I1. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

public final class CompletionHandle: @unchecked Sendable {
    private let lock = NSLock()
    private var result: Result<Completion, Error>?
    private var continuation: CheckedContinuation<Completion, Error>?

    public init() {}

    public func value() async throws -> Completion {
        try await withCheckedThrowingContinuation { (c: CheckedContinuation<Completion, Error>) in
            let ready: Result<Completion, Error>? = lock.withLock {
                if let result { return result }
                continuation = c
                return nil
            }
            if let ready { c.resume(with: ready) }
        }
    }

    fileprivate func fulfil(_ outcome: Result<Completion, Error>) {
        let waiter: CheckedContinuation<Completion, Error>? = lock.withLock {
            guard result == nil else { return nil }
            result = outcome
            defer { continuation = nil }
            return continuation
        }
        waiter?.resume(with: outcome)
    }
}

private struct SchedulerStopped: Error {}

/// The one loop that owns the GPU (spec 0001 section 4.2). A waiting request
/// always runs before the next training micro-step.
public final class Scheduler: @unchecked Sendable {
    /// A request being served: batch of one, with its own KV cache.
    private final class Active {
        let request: InferenceRequest
        let handle: CompletionHandle
        let enqueued: UInt64
        var cache: [KVCache]?
        var tokens: [Int] = []
        var last = 0
        var firstToken: UInt64 = 0
        init(_ r: Pending) {
            request = r.request
            handle = r.handle
            enqueued = r.enqueued
        }
    }

    private struct Pending {
        var request: InferenceRequest
        var handle: CompletionHandle
        var enqueued: UInt64
    }

    private let base: BaseModel
    private let bank: AdapterBank
    private let cond = NSCondition()
    // Guarded by `cond`.
    private var queue: [Pending] = []
    private var trainer: Trainer?
    private var reports: [MicroStepReport] = []
    private var stopRequested = false
    private var started = false
    private var finished = false
    private var trainingInFlight = false
    private var skips = 0
    private var detachWaiters: [CheckedContinuation<Void, Never>] = []
    /// Trainers detached or replaced since the loop last looked; the loop thread discards
    /// their suspended micro-steps, so no MLX array is released from a caller's thread.
    private var discards: [Trainer] = []
    private let done = DispatchGroup()
    private let headroom: Int
    private let cacheLimitBytes: Int?
    private let memory: @Sendable () -> (active: Int, limit: Int)
    // Loop-thread only.
    private var active: Active?

    /// - Parameter trainingHeadroomBytes: a micro-step runs only while MLX active memory
    ///   plus this headroom stays under MLX's memory limit. The default, 1.5 GB, covers the
    ///   1.19 GB peak increase the A3 run measured.
    /// - Parameter mlxCacheLimitBytes: `start()` sets MLX's buffer cache limit (`Memory.cacheLimit`)
    ///   to this; nil leaves the global untouched. The default is 1 GiB (design 0003, amendment 12).
    public convenience init(
        base: BaseModel, bank: AdapterBank, trainingHeadroomBytes: Int = Scheduler.defaultHeadroomBytes,
        mlxCacheLimitBytes: Int? = Scheduler.defaultMLXCacheLimitBytes
    ) {
        self.init(
            base: base, bank: bank, trainingHeadroomBytes: trainingHeadroomBytes,
            mlxCacheLimitBytes: mlxCacheLimitBytes,
            memory: { (active: Memory.activeMemory, limit: Memory.memoryLimit) })
    }

    /// `memory` reads MLX active memory and the memory limit; tests replace it.
    internal init(
        base: BaseModel, bank: AdapterBank, trainingHeadroomBytes: Int = Scheduler.defaultHeadroomBytes,
        mlxCacheLimitBytes: Int? = nil,
        memory: @escaping @Sendable () -> (active: Int, limit: Int)
    ) {
        self.base = base
        self.bank = bank
        self.headroom = trainingHeadroomBytes
        self.cacheLimitBytes = mlxCacheLimitBytes
        self.memory = memory
    }

    public static let defaultHeadroomBytes = 1_500_000_000

    /// 1 GiB: the cache cap the A2 cache-cap report measured.
    public static let defaultMLXCacheLimitBytes = 1 << 30

    /// Times the loop passed over a waiting job because memory headroom was short.
    public var memorySkips: Int { cond.withLock { skips } }

    public func start() {
        cond.lock()
        if started || stopRequested { cond.unlock(); return }
        started = true
        cond.unlock()
        if let cacheLimitBytes { Memory.cacheLimit = cacheLimitBytes }
        done.enter()
        let thread = Thread { [self] in
            run()
            done.leave()
        }
        thread.name = "uli.scheduler"
        thread.stackSize = 16 << 20
        thread.start()
    }

    public func stop() async {
        if requestStop() {
            await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                done.notify(queue: .global()) { c.resume() }
            }
        } else {
            failPending()
        }
    }

    /// Sets the stop flag; returns whether the loop thread was started.
    private func requestStop() -> Bool {
        cond.lock()
        defer { cond.unlock() }
        stopRequested = true
        cond.broadcast()
        return started
    }

    public func submit(_ request: InferenceRequest) -> CompletionHandle {
        let handle = CompletionHandle()
        let now = DispatchTime.now().uptimeNanoseconds
        cond.lock()
        if stopRequested {
            cond.unlock()
            handle.fulfil(.failure(SchedulerStopped()))
            return handle
        }
        queue.append(Pending(request: request, handle: handle, enqueued: now))
        cond.broadcast()
        cond.unlock()
        return handle
    }

    /// Trains `trainer` in the gaps until it finishes or `detachJob` is called.
    public func attach(_ trainer: Trainer) {
        cond.lock()
        if let old = self.trainer, old !== trainer { discards.append(old) }
        self.trainer = trainer
        cond.broadcast()
        cond.unlock()
    }

    /// Stops scheduling micro-steps. A micro-step already running still finishes after this
    /// returns; use `detachJobAndWait` to know it is done.
    public func detachJob() {
        cond.lock()
        if let old = trainer { discards.append(old) }
        trainer = nil
        cond.broadcast()
        cond.unlock()
    }

    /// Like `detachJob`, and returns only after any in-flight micro-step has finished and
    /// its report is recorded.
    public func detachJobAndWait() async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            cond.lock()
            if let old = trainer { discards.append(old) }
            trainer = nil
            cond.broadcast()
            if trainingInFlight {
                detachWaiters.append(c)
                cond.unlock()
            } else {
                cond.unlock()
                c.resume()
            }
        }
    }

    public var microStepReports: [MicroStepReport] {
        cond.lock()
        defer { cond.unlock() }
        return reports
    }

    // MARK: Loop

    private enum Unit {
        case serve
        case train(Trainer)
        case exit
    }

    private func nextUnit() -> Unit {
        cond.lock()
        defer { cond.unlock() }
        while true {
            if stopRequested { return .exit }
            if !discards.isEmpty {
                let dropped = discards
                discards = []
                cond.unlock()
                for t in dropped { t.discardSuspended() }
                cond.lock()
                continue
            }
            if active != nil || !queue.isEmpty { return .serve }
            if let trainer, !trainer.isFinished {
                let m = memory()
                if m.active + headroom < m.limit {
                    trainingInFlight = true
                    return .train(trainer)
                }
                // Not enough memory: wait for a request, and look again soon.
                skips += 1
                _ = cond.wait(until: Date().addingTimeInterval(0.05))
                continue
            }
            cond.wait()
        }
    }

    private func run() {
        (base.model as Module).train(false)
        while true {
            switch nextUnit() {
            case .exit:
                failActive()
                failPending()
                cond.lock()
                finished = true
                cond.unlock()
                return
            case .serve:
                servingStep()
            case .train(let t):
                trainingStep(t)
            }
        }
    }

    /// One training unit: pieces of the current micro-step, until it ends or a request is
    /// waiting, the job is detached, or a stop is requested. The lock is never held while
    /// `advance` runs.
    private func trainingStep(_ t: Trainer) {
        var report: MicroStepReport?
        var failed = false
        do {
            report = try t.advance(shouldYield: { [self] in
                cond.lock()
                defer { cond.unlock() }
                return active != nil || !queue.isEmpty || stopRequested || trainer !== t
            })
        } catch {
            // `jobFinished` or a failed step: either way this job is done.
            failed = true
        }
        cond.lock()
        let detached = trainer !== t
        if let report { reports.append(report) }
        if failed, trainer === t { trainer = nil }
        cond.unlock()
        // A suspended micro-step of a detached job is dropped: no update, no report.
        if detached || failed { t.discardSuspended() }
        cond.lock()
        trainingInFlight = false
        let waiters = detachWaiters
        detachWaiters = []
        cond.unlock()
        for w in waiters { w.resume() }
    }

    private func failActive() {
        if let a = active {
            a.handle.fulfil(.failure(SchedulerStopped()))
            active = nil
        }
    }

    private func failPending() {
        cond.lock()
        let waiting = queue
        queue = []
        cond.unlock()
        for p in waiting { p.handle.fulfil(.failure(SchedulerStopped())) }
    }

    /// One serving step: the prompt prefill, or one greedy decode token.
    private func servingStep() {
        if active == nil {
            cond.lock()
            let next = queue.isEmpty ? nil : queue.removeFirst()
            cond.unlock()
            guard let next else { return }
            active = Active(next)
        }
        guard let a = active else { return }
        do {
            let model = base.model
            if a.request.maxTokens <= 0 {
                finish(a)
                return
            }
            try bank.setActive(a.request.adapter)
            let input: MLXArray
            if a.cache == nil {
                a.cache = try model.newCache(parameters: nil)
                input = MLXArray(a.request.promptTokens)[.newAxis]
            } else {
                input = MLXArray([a.last])[.newAxis]
            }
            let logits = model(input, cache: a.cache)
            let token = argMax(logits[0, -1], axis: -1)
            let id = token.item(Int.self)
            if a.tokens.isEmpty { a.firstToken = DispatchTime.now().uptimeNanoseconds }
            if a.request.stopTokens.contains(id) {
                finish(a)
                return
            }
            a.tokens.append(id)
            a.last = id
            if a.tokens.count >= a.request.maxTokens { finish(a) }
        } catch {
            a.handle.fulfil(.failure(error))
            active = nil
        }
    }

    private func finish(_ a: Active) {
        let now = DispatchTime.now().uptimeNanoseconds
        let first = a.firstToken == 0 ? now : a.firstToken
        a.handle.fulfil(
            .success(
                Completion(
                    tokens: a.tokens, enqueuedNanos: a.enqueued, firstTokenNanos: first,
                    finishedNanos: now)))
        active = nil
    }
}
