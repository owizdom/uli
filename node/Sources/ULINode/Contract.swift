// The M0 seam contract: docs/design/0001-node-m0-seams.md.
//
// Every public type the M0 tests target, with stub bodies that throw
// `ULIError.unimplemented`. Wave 3 replaces the bodies, never the signatures;
// a signature change goes through the design record first.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

// MARK: - Errors and names

public enum ULIError: Error, Equatable, Sendable {
    case unimplemented(String)
    case unknownAdapter(AdapterID)
    /// The adapter layer has not been installed into the model.
    case notInstalled
    /// An `AdapterBank` is already installed in this model.
    case alreadyInstalled
    /// The trainer has consumed every example for every epoch.
    case jobFinished
}

public struct AdapterID: Hashable, Sendable, CustomStringConvertible {
    public let raw: String
    public init(_ raw: String) { self.raw = raw }
    public var description: String { raw }
}

// MARK: - Adapters

public struct AdapterConfig: Sendable, Equatable {
    /// Keys relative to one decoder layer. Spec 0001 section 4.3: attention,
    /// gated-delta output and MLP projections; never the four fused
    /// gated-delta input projections.
    public static let v1Targets: [String] = [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "linear_attn.out_proj",
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    ]

    public var rank: Int
    public var scale: Float
    public var targets: [String]

    public init(rank: Int = 8, scale: Float = 10.0, targets: [String] = AdapterConfig.v1Targets) {
        self.rank = rank
        self.scale = scale
        self.targets = targets
    }
}

// MARK: - Base model

/// The resident base model and its tokenizer. Loaded once per node.
public final class BaseModel: @unchecked Sendable {
    public let model: any LLMModel
    public let tokenizer: any Tokenizer

    public init(model: any LLMModel, tokenizer: any Tokenizer) {
        self.model = model
        self.tokenizer = tokenizer
    }

    /// Loads a Qwen3.5 MLX artifact through `LLMModelFactory`, never the VLM
    /// factory (wave 0 report, Q3).
    public static func load(directory: URL) async throws -> BaseModel {
        throw ULIError.unimplemented("BaseModel.load")
    }
}

/// Installs uli's adapter layer into the base model once and holds any number
/// of adapters. Exactly one adapter, or none, is active per forward pass.
public final class AdapterBank: @unchecked Sendable {
    public init(base: BaseModel, targets: [String] = AdapterConfig.v1Targets) throws {
        throw ULIError.unimplemented("AdapterBank.init")
    }

    public var adapterIDs: [AdapterID] { [] }
    public var active: AdapterID? { nil }

    public func create(_ id: AdapterID, config: AdapterConfig, seed: UInt64) throws {
        throw ULIError.unimplemented("AdapterBank.create")
    }

    public func remove(_ id: AdapterID) throws {
        throw ULIError.unimplemented("AdapterBank.remove")
    }

    /// Takes effect on the next forward pass. `nil` selects the base model alone.
    public func setActive(_ id: AdapterID?) throws {
        throw ULIError.unimplemented("AdapterBank.setActive")
    }

    /// The adapter's low-rank arrays, flattened by module path.
    public func parameters(of id: AdapterID) throws -> [String: MLXArray] {
        throw ULIError.unimplemented("AdapterBank.parameters")
    }

    public func save(_ id: AdapterID, to url: URL) throws {
        throw ULIError.unimplemented("AdapterBank.save")
    }

    public func load(_ id: AdapterID, from url: URL, config: AdapterConfig) throws {
        throw ULIError.unimplemented("AdapterBank.load")
    }
}

// MARK: - Training

public struct TrainingExample: Sendable, Codable, Equatable {
    public var prompt: String
    public var completion: String

    public init(prompt: String, completion: String) {
        self.prompt = prompt
        self.completion = completion
    }
}

public struct TrainingConfig: Sendable, Equatable {
    /// Cap on tokens in one micro-step; bounds the added wait (spec 4.2).
    public var maxTokens: Int
    /// Micro-steps per optimizer update.
    public var accumulation: Int
    public var learningRate: Float
    public var seed: UInt64
    public var epochs: Int

    public init(
        maxTokens: Int = 256, accumulation: Int = 4, learningRate: Float = 1e-4,
        seed: UInt64 = 0, epochs: Int = 1
    ) {
        self.maxTokens = maxTokens
        self.accumulation = accumulation
        self.learningRate = learningRate
        self.seed = seed
        self.epochs = epochs
    }
}

public struct MicroStepReport: Sendable, Equatable {
    public var loss: Float
    public var tokens: Int
    public var optimizerUpdated: Bool
    public var durationNanos: UInt64
    /// `DispatchTime` uptime nanoseconds at the start and end of the micro-step.
    public var startNanos: UInt64
    public var endNanos: UInt64

    public init(
        loss: Float, tokens: Int, optimizerUpdated: Bool, durationNanos: UInt64,
        startNanos: UInt64 = 0, endNanos: UInt64 = 0
    ) {
        self.loss = loss
        self.tokens = tokens
        self.optimizerUpdated = optimizerUpdated
        self.durationNanos = durationNanos
        self.startNanos = startNanos
        self.endNanos = endNanos
    }
}

/// Trains one adapter, one micro-step per call (design 0001, invariants 4 to 6).
public final class Trainer: @unchecked Sendable {
    public init(
        base: BaseModel, bank: AdapterBank, adapter: AdapterID,
        examples: [TrainingExample], config: TrainingConfig
    ) throws {
        throw ULIError.unimplemented("Trainer.init")
    }

    public var isFinished: Bool { false }
    public var microSteps: Int { 0 }
    public var optimizerUpdates: Int { 0 }

    /// Runs one micro-step and returns only after every array it produced is
    /// evaluated. Throws `ULIError.jobFinished` once the data is exhausted.
    public func microStep() throws -> MicroStepReport {
        throw ULIError.unimplemented("Trainer.microStep")
    }
}

// MARK: - Serving and scheduling

public struct InferenceRequest: Sendable, Equatable {
    public var id: UInt64
    public var promptTokens: [Int]
    public var maxTokens: Int
    public var adapter: AdapterID?
    public var stopTokens: Set<Int>

    public init(
        id: UInt64, promptTokens: [Int], maxTokens: Int,
        adapter: AdapterID? = nil, stopTokens: Set<Int> = []
    ) {
        self.id = id
        self.promptTokens = promptTokens
        self.maxTokens = maxTokens
        self.adapter = adapter
        self.stopTokens = stopTokens
    }
}

/// A greedy generation result. Times are `DispatchTime` uptime nanoseconds.
public struct Completion: Sendable, Equatable {
    public var tokens: [Int]
    public var enqueuedNanos: UInt64
    public var firstTokenNanos: UInt64
    public var finishedNanos: UInt64

    public init(tokens: [Int], enqueuedNanos: UInt64, firstTokenNanos: UInt64, finishedNanos: UInt64) {
        self.tokens = tokens
        self.enqueuedNanos = enqueuedNanos
        self.firstTokenNanos = firstTokenNanos
        self.finishedNanos = finishedNanos
    }
}

public final class CompletionHandle: @unchecked Sendable {
    public init() {}

    public func value() async throws -> Completion {
        throw ULIError.unimplemented("CompletionHandle.value")
    }
}

/// The one loop that owns the GPU (spec 0001 section 4.2). A waiting request
/// always runs before the next training micro-step.
public final class Scheduler: @unchecked Sendable {
    public init(base: BaseModel, bank: AdapterBank) {}

    public func start() {}

    public func stop() async {}

    public func submit(_ request: InferenceRequest) -> CompletionHandle {
        CompletionHandle()
    }

    /// Trains `trainer` in the gaps until it finishes or `detachJob` is called.
    public func attach(_ trainer: Trainer) {}

    public func detachJob() {}

    public var microStepReports: [MicroStepReport] { [] }
}
