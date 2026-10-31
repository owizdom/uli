// Design 0006 section 10.8: one uli node inside a program that builds its own engine, such as
// the patched Darkbloom provider. It bundles the base, adapter bank, store, a hosted
// `EngineScheduler`, the training gate and, with a hub, a `JobRunner`.
//
// Declarations only, from track C6. The bodies throw `ULIError.unimplemented` or refuse until
// track F31 implements them; the signatures are the contract. Nothing here reads or copies
// Layr-Labs/d-inference.

import Foundation
import MLXLLM
import MLXLMCommon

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
            throw ULIError.unimplemented
        }
    }

    public static let defaultAdaptersDirectory =
        URL(fileURLWithPath: NSHomeDirectory() + "/.uli/node/adapters")
    public static let defaultJobsDirectory =
        URL(fileURLWithPath: NSHomeDirectory() + "/.uli/node/jobs")

    /// `baseID` exactly: `.base`. `baseID + ":" + id`: `.adapter`, after
    /// `AdapterStore.validate`, which throws `invalidAdapterID`. Anything else: `.notHosted`.
    public static func route(model: String, baseID: String) throws -> Route {
        throw ULIError.unimplemented
    }

    /// The table of section 10.6, rule 7.
    public static func refusal(for error: Error) -> Refusal {
        Refusal(status: 500, code: "internal_error", message: "\(ULIError.unimplemented)")
    }

    public static func identity(modelDirectory: URL) throws -> BaseIdentity {
        throw ULIError.unimplemented
    }

    private let storedOptions: Options
    private let storedScheduler: EngineScheduler
    private let storedStore: AdapterStore

    /// Accepts a `Qwen35Model` that is not a `Qwen35MoEModel`, or a `Qwen35TextModel`; else
    /// ULIError.invalidConfig. Installs the bank on `model` (`alreadyInstalled` on a second
    /// node), opens the store with `maxResident` = `maxAdaptersPerBatch + 1`, and builds
    /// `EngineScheduler(hosting:)` with `TrainingGate.live()`.
    public init(
        model: any LLMModel, tokenizer: any MLXLMCommon.Tokenizer,
        identity: BaseIdentity, options: Options
    ) throws {
        throw ULIError.unimplemented
    }

    public var options: Options { storedOptions }
    public var loopObserver: any CBv2LoopObserver { storedScheduler.loopObserver }
    public var scheduler: EngineScheduler { storedScheduler }
    public var store: AdapterStore { storedStore }

    /// Wrapped projections, for the attach log line.
    public var siteCount: Int { 0 }

    /// `attachEngine`, then `start`, then with a hub a `JobRunner` whose `run()` task it owns.
    public func engineStarted(_ engine: EngineV2) throws {
        throw ULIError.unimplemented
    }

    public func admit(_ adapter: AdapterID) async throws {
        throw ULIError.unimplemented
    }

    public func release(_ adapter: AdapterID) {}

    public func bind(_ id: CBv2RequestID, adapter: AdapterID?) {}

    /// Also records one finished request in the node's RequestMeter.
    public func unbind(_ id: CBv2RequestID) {}

    /// Cancels and awaits the runner, then stops the scheduler. Never shuts the engine down.
    public func stop() async {}
}
