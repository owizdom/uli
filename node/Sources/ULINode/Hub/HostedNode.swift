// Design 0006 section 10.8: one uli node inside a program that builds its own engine, such as
// the patched Darkbloom provider. It bundles the base, adapter bank, store, a hosted
// `EngineScheduler`, the training gate and, with a hub, a `JobRunner`.
//
// Track F31 implements the bodies of the signatures track C6 declared. Nothing here reads or
// copies Layr-Labs/d-inference.

import Foundation
import MLXLLM
import MLXLMCommon
import MLXNN
import ULIMeasure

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

        public init(
            baseID: String, advertisedURL: String,
            adaptersDirectory: URL = HostedNode.defaultAdaptersDirectory,
            jobsDirectory: URL = HostedNode.defaultJobsDirectory,
            hubURL: URL? = nil, apiKey: String? = nil,
            nodeID: String = "darkbloom-local", maxAdaptersPerBatch: Int = 4
        ) {
            self.baseID = baseID
            self.advertisedURL = advertisedURL
            self.adaptersDirectory = adaptersDirectory
            self.jobsDirectory = jobsDirectory
            self.hubURL = hubURL
            self.apiKey = apiKey
            self.nodeID = nodeID
            self.maxAdaptersPerBatch = maxAdaptersPerBatch
        }

        /// The table of section 10.7. ULIError.invalidConfig for ULI_HUB_URL with no key.
        public static func fromEnvironment(
            _ environment: [String: String], defaultBaseID: String, advertisedURL: String
        ) throws -> Options {
            func value(_ name: String) -> String? {
                guard let text = environment[name], !text.isEmpty else { return nil }
                return text
            }
            let home = value("HOME")
            func directory(_ name: String, _ tail: String, _ fallback: URL) -> URL {
                if let path = value(name) { return URL(fileURLWithPath: path) }
                if let home { return URL(fileURLWithPath: home + tail) }
                return fallback
            }
            var hubURL: URL?
            var apiKey: String?
            if let text = value("ULI_HUB_URL") {
                guard let url = URL(string: text), url.scheme != nil, url.host != nil else {
                    throw ULIError.invalidConfig("ULI_HUB_URL '\(text)' is not a URL")
                }
                hubURL = url
                if let key = value("ULI_API_KEY") {
                    apiKey = key
                } else {
                    let file = URL(fileURLWithPath: (home ?? NSHomeDirectory()) + "/.uli/hub/api-key")
                    if let contents = try? String(contentsOf: file, encoding: .utf8) {
                        let key = contents.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !key.isEmpty { apiKey = key }
                    }
                }
                guard apiKey != nil else {
                    throw ULIError.invalidConfig(
                        "ULI_HUB_URL is set: set ULI_API_KEY or create ~/.uli/hub/api-key")
                }
            }
            return Options(
                baseID: value("ULI_BASE_ID") ?? defaultBaseID,
                advertisedURL: value("ULI_ADVERTISE_URL") ?? advertisedURL,
                adaptersDirectory: directory(
                    "ULI_ADAPTERS_DIR", "/.uli/node/adapters", HostedNode.defaultAdaptersDirectory),
                jobsDirectory: directory(
                    "ULI_JOBS_DIR", "/.uli/node/jobs", HostedNode.defaultJobsDirectory),
                hubURL: hubURL, apiKey: apiKey, nodeID: value("ULI_NODE_ID") ?? "darkbloom-local")
        }
    }

    public static let defaultAdaptersDirectory =
        URL(fileURLWithPath: NSHomeDirectory() + "/.uli/node/adapters")
    public static let defaultJobsDirectory =
        URL(fileURLWithPath: NSHomeDirectory() + "/.uli/node/jobs")

    /// `baseID` exactly: `.base`. `baseID + ":" + id`: `.adapter`, after
    /// `AdapterStore.validate`, which throws `invalidAdapterID`. Anything else: `.notHosted`.
    public static func route(model: String, baseID: String) throws -> Route {
        if model == baseID { return .base }
        let prefix = baseID + ":"
        if model.hasPrefix(prefix) {
            return .adapter(try AdapterStore.validate(String(model.dropFirst(prefix.count))))
        }
        return .notHosted
    }

    /// The table of section 10.6, rule 7.
    public static func refusal(for error: Error) -> Refusal {
        switch error as? ULIError {
        case .invalidAdapterID(let id)?:
            return Refusal(
                status: 400, code: "invalid_adapter_id", message: "'\(id)' is not a valid adapter id")
        case .unknownAdapter(let id)?:
            return Refusal(
                status: 404, code: "adapter_not_found", message: "adapter '\(id)' is not stored")
        case .adapterNotServable(let id)?:
            return Refusal(
                status: 409, code: "adapter_training",
                message: "adapter '\(id)' is being trained and cannot be served")
        case .adapterRowMismatch?:
            return Refusal(
                status: 409, code: "adapters_disabled",
                message: "adapter requests are disabled after an engine fault")
        case .adapterCacheFull?, .engineRefused?:
            return Refusal(
                status: 429, code: "engine_capacity", message: "the engine is at capacity, retry later")
        case .stopped?:
            return Refusal(status: 503, code: "stopped", message: "the node is shutting down")
        default:
            return Refusal(status: 500, code: "internal_error", message: "\(error)")
        }
    }

    /// uli-node's rule: the resolved directory's last component, with revision and weight hash
    /// from `ModelProbe`.
    public static func identity(modelDirectory: URL) throws -> BaseIdentity {
        let directory = modelDirectory.resolvingSymlinksInPath()
        let info = try ModelProbe.probe(directory: directory)
        return BaseIdentity(
            artifact: directory.lastPathComponent, revision: info.revision ?? "unknown",
            weightHash: info.weightHash)
    }

    private let storedOptions: Options
    private let storedScheduler: EngineScheduler
    private let storedStore: AdapterStore
    private let base: BaseModel
    private let bank: AdapterBank
    private let identity: BaseIdentity
    private let meter = RequestMeter()
    private let lock = NSLock()
    private var runner: Task<Void, Never>?

    /// Accepts a `Qwen35Model` that is not a `Qwen35MoEModel`, or a `Qwen35TextModel`; else
    /// ULIError.invalidConfig. Installs the bank on `model` (`alreadyInstalled` on a second
    /// node), opens the store with `maxResident` = `maxAdaptersPerBatch + 1`, and builds
    /// `EngineScheduler(hosting:)` with `TrainingGate.live()`.
    public init(
        model: any LLMModel, tokenizer: any MLXLMCommon.Tokenizer,
        identity: BaseIdentity, options: Options
    ) throws {
        let supported: Bool
        if model is Qwen35MoEModel {
            supported = false
        } else {
            supported = model is Qwen35Model || model is Qwen35TextModel
        }
        guard supported else {
            throw ULIError.invalidConfig(
                "HostedNode needs a Qwen35Model or Qwen35TextModel, got \(type(of: model))")
        }
        let base = BaseModel(model: model, tokenizer: tokenizer)
        let bank = try AdapterBank(base: base)
        let store = try AdapterStore(
            directory: options.adaptersDirectory, bank: bank, base: identity,
            maxResident: options.maxAdaptersPerBatch + 1)
        var config = EngineSchedulerConfig()
        config.maxAdaptersPerBatch = options.maxAdaptersPerBatch
        self.storedScheduler = try EngineScheduler(
            hosting: base, bank: bank, store: store, config: config, gate: .live())
        self.storedOptions = options
        self.storedStore = store
        self.base = base
        self.bank = bank
        self.identity = identity
    }

    public var options: Options { storedOptions }
    public var loopObserver: any CBv2LoopObserver { storedScheduler.loopObserver }
    public var scheduler: EngineScheduler { storedScheduler }
    public var store: AdapterStore { storedStore }

    /// Wrapped projections, for the attach log line.
    public var siteCount: Int {
        (base.model as Module).namedModules().filter { $0.1 is AdapterLayerProtocol }.count
    }

    /// `attachEngine`, then `start`, then with a hub a `JobRunner` whose `run()` task it owns.
    public func engineStarted(_ engine: EngineV2) throws {
        var hub: HubClient?
        if let url = storedOptions.hubURL {
            guard let key = storedOptions.apiKey, !key.isEmpty else {
                throw ULIError.invalidConfig("a hub URL needs an api key")
            }
            hub = HubClient(baseURL: url, apiKey: key)
        }
        try storedScheduler.attachEngine(engine)
        storedScheduler.start()
        guard let hub else { return }
        let job = JobRunner(
            hub: hub,
            identity: NodeIdentity(
                node: storedOptions.nodeID, instance: UUID().uuidString.lowercased(),
                url: storedOptions.advertisedURL, base: storedOptions.baseID,
                baseIdentity: identity, kind: "darkbloom-provider"),
            scheduler: storedScheduler, base: base, bank: bank, store: storedStore,
            jobsDirectory: storedOptions.jobsDirectory, meter: meter)
        lock.withLock { runner = Task { await job.run() } }
    }

    public func admit(_ adapter: AdapterID) async throws {
        try await storedScheduler.admitHosted(adapter)
    }

    public func release(_ adapter: AdapterID) {
        storedScheduler.releaseHosted(adapter)
    }

    public func bind(_ id: CBv2RequestID, adapter: AdapterID?) {
        storedScheduler.bindHosted(id, adapter: adapter)
    }

    /// Also records one finished request in the node's RequestMeter.
    public func unbind(_ id: CBv2RequestID) {
        storedScheduler.unbindHosted(id)
        meter.record(now: Double(DispatchTime.now().uptimeNanoseconds) / 1e9)
    }

    /// Cancels and awaits the runner, then stops the scheduler. Never shuts the engine down.
    public func stop() async {
        let task = lock.withLock { () -> Task<Void, Never>? in
            let task = runner
            runner = nil
            return task
        }
        task?.cancel()
        await task?.value
        await storedScheduler.stop()
    }
}
