// Design 0005 section 3.4: one training job on this node, driven by the hub's heartbeat replies.

import Foundation

public struct NodeIdentity: Sendable {
    public var node: String, instance: String, url: String, base: String
    public var baseIdentity: BaseIdentity

    public init(node: String, instance: String, url: String, base: String, baseIdentity: BaseIdentity) {
        self.node = node
        self.instance = instance
        self.url = url
        self.base = base
        self.baseIdentity = baseIdentity
    }
}

public final class JobRunner: @unchecked Sendable {
    private let hub: any HubTransport
    private let identity: NodeIdentity
    private let scheduler: EngineScheduler
    private let base: BaseModel
    private let bank: AdapterBank
    private let store: AdapterStore
    private let jobsDirectory: URL
    private let meter: RequestMeter

    public init(
        hub: any HubTransport, identity: NodeIdentity, scheduler: EngineScheduler,
        base: BaseModel, bank: AdapterBank, store: AdapterStore,
        jobsDirectory: URL, meter: RequestMeter
    ) {
        self.hub = hub
        self.identity = identity
        self.scheduler = scheduler
        self.base = base
        self.bank = bank
        self.store = store
        self.jobsDirectory = jobsDirectory
        self.meter = meter
    }

    /// Removes every entry under the jobs directory.
    public func clearJobsDirectory() throws { throw ULIError.unimplemented }

    /// One round: heartbeat, then the step the job's phase calls for.
    public func tick() async { fatalError("unimplemented") }

    /// Clears the jobs directory, then ticks every 2 s until cancelled.
    public func run() async { fatalError("unimplemented") }

    /// One of idle, preparing, training, finishing, ended.
    public var phase: String { fatalError("unimplemented") }
}
