// Track C2 stubs. Design 0004 sections 1 and 10; implementers replace bodies, never signatures.

import Foundation
import MLXLMCommon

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

public final class EngineScheduler: ServingScheduler, @unchecked Sendable {
    public init(
        base: BaseModel, bank: AdapterBank, store: AdapterStore?,
        config: EngineSchedulerConfig = .init(), gate: TrainingGate
    ) throws {
        throw ULIError.unimplemented("EngineScheduler.init")
    }

    public func start() { fatalError("unimplemented: EngineScheduler.start") }
    public func stop() async { fatalError("unimplemented: EngineScheduler.stop") }
    public func submit(_ request: InferenceRequest) -> CompletionHandle {
        fatalError("unimplemented: EngineScheduler.submit")
    }
    public func attach(_ trainer: Trainer) { fatalError("unimplemented: EngineScheduler.attach") }
    public func detachJob() { fatalError("unimplemented: EngineScheduler.detachJob") }
    public func detachJobAndWait() async { fatalError("unimplemented: EngineScheduler.detachJobAndWait") }
    public var microStepReports: [MicroStepReport] {
        fatalError("unimplemented: EngineScheduler.microStepReports")
    }
    public var memorySkips: Int { fatalError("unimplemented: EngineScheduler.memorySkips") }

    public func stream(_ request: InferenceRequest) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { $0.finish(throwing: ULIError.unimplemented("EngineScheduler.stream")) }
    }
    public func cancel(_ id: UInt64) { fatalError("unimplemented: EngineScheduler.cancel") }
    public var gateSkips: [TrainingGate.Reason: Int] {
        fatalError("unimplemented: EngineScheduler.gateSkips")
    }
    public var stats: EngineStats { fatalError("unimplemented: EngineScheduler.stats") }

    // Internal test seams (design 0004 section 11.3). Stubs return empty values so a red run
    // fails on expectations instead of crashing; track F14 implements them.
    var eventLog: [(kind: String, ids: [UInt64])] { [] }
    var testPieceHook: (@Sendable (Int) -> Void)? {
        get { nil }
        set {}
    }
    var testIdleEndHook: (@Sendable () -> Void)? {
        get { nil }
        set {}
    }
    func testForceUntargetedForwards(_ n: Int) {}
    func mtpMetricsSnapshot() -> CBv2MTPMetrics? { nil }
    func usage(of id: UInt64) -> CBv2Usage? { nil }
}
