// The M0 seam contract's shared value types: docs/design/0001-node-m0-seams.md.
//
// BaseModel.swift, AdapterBank.swift, Trainer.swift and Scheduler.swift hold
// the reference types, one file per implementation track. Implementations
// replace bodies, never signatures; a signature change goes through the
// design record first.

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
    /// Epochs at the end of the job over which the learning rate falls linearly from
    /// `learningRate` toward `learningRate / (steps in the decay)`; 0 keeps it constant.
    /// A value above `epochs` decays over the whole job (`Trainer.learningRate`).
    public var decayEpochs: Int

    public init(
        maxTokens: Int = 256, accumulation: Int = 4, learningRate: Float = 1e-4,
        seed: UInt64 = 0, epochs: Int = 1, decayEpochs: Int = 0
    ) {
        self.maxTokens = maxTokens
        self.accumulation = accumulation
        self.learningRate = learningRate
        self.seed = seed
        self.epochs = epochs
        self.decayEpochs = decayEpochs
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
    /// Pieces the micro-step ran in, and the longest one (design 0003).
    public var pieces: Int
    public var longestPieceNanos: UInt64
    /// Time spent running pieces and the end-of-step update, excluding the
    /// time the micro-step spent suspended between `advance` calls.
    public var computeNanos: UInt64
    /// Kind of the longest piece: `embed`, `forward`, `head`, `backward` or `update`
    /// (design 0003, amendment 9). Empty when the producer does not name it.
    public var longestPieceKind: String
    /// Nanoseconds each piece took, in piece order, measured as `max(elapsed, 1)` like
    /// `computeNanos`; the maximum equals `longestPieceNanos` (design 0003, amendment 14).
    /// Empty when the producer does not record it.
    public var pieceNanos: [UInt64]
    /// The learning rate the micro-step's optimizer update used; nil when it applied no update
    /// (`optimizerUpdated` is false).
    public var learningRate: Float?

    public init(
        loss: Float, tokens: Int, optimizerUpdated: Bool, durationNanos: UInt64,
        startNanos: UInt64 = 0, endNanos: UInt64 = 0,
        pieces: Int = 1, longestPieceNanos: UInt64 = 0, computeNanos: UInt64 = 0,
        longestPieceKind: String = "", pieceNanos: [UInt64] = [], learningRate: Float? = nil
    ) {
        self.loss = loss
        self.tokens = tokens
        self.optimizerUpdated = optimizerUpdated
        self.durationNanos = durationNanos
        self.startNanos = startNanos
        self.endNanos = endNanos
        self.pieces = pieces
        self.longestPieceNanos = longestPieceNanos
        self.computeNanos = computeNanos
        self.longestPieceKind = longestPieceKind
        self.pieceNanos = pieceNanos
        self.learningRate = learningRate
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
