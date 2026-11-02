// Design 0005 section 3.3: Codable mirrors of hub/wire, with the same JSON keys.

import Foundation

public struct HubAdapters: Codable, Sendable, Equatable {
    public var stored: [String], resident: [String]
    public var maxResident: Int

    public init(stored: [String], resident: [String], maxResident: Int) {
        self.stored = stored
        self.resident = resident
        self.maxResident = maxResident
    }
}

public struct HubLoad: Codable, Sendable, Equatable {
    public var requestsPerMinute: Double, trainingShare: Double, longestPieceSeconds: Double

    public init(requestsPerMinute: Double, trainingShare: Double, longestPieceSeconds: Double) {
        self.requestsPerMinute = requestsPerMinute
        self.trainingShare = trainingShare
        self.longestPieceSeconds = longestPieceSeconds
    }
}

public struct HubLosses: Codable, Sendable, Equatable {
    public var from: Int
    public var values: [Double]

    public init(from: Int, values: [Double]) {
        self.from = from
        self.values = values
    }
}

public struct HubNodeJob: Codable, Sendable, Equatable {
    public var id: String, phase: String
    public var microSteps: Int, updates: Int
    /// Tokens trained on so far, exact (design 0009, D7). A report without the field reads as 0.
    public var tokens: Int
    public var losses: HubLosses
    public var outcome: String, error: String
    public var dataDeleted: Bool

    public init(
        id: String, phase: String, microSteps: Int, updates: Int, losses: HubLosses,
        outcome: String, error: String, dataDeleted: Bool, tokens: Int = 0
    ) {
        self.id = id
        self.phase = phase
        self.microSteps = microSteps
        self.updates = updates
        self.tokens = tokens
        self.losses = losses
        self.outcome = outcome
        self.error = error
        self.dataDeleted = dataDeleted
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        phase = try c.decode(String.self, forKey: .phase)
        microSteps = try c.decode(Int.self, forKey: .microSteps)
        updates = try c.decode(Int.self, forKey: .updates)
        tokens = try c.decodeIfPresent(Int.self, forKey: .tokens) ?? 0
        losses = try c.decode(HubLosses.self, forKey: .losses)
        outcome = try c.decode(String.self, forKey: .outcome)
        error = try c.decode(String.self, forKey: .error)
        dataDeleted = try c.decode(Bool.self, forKey: .dataDeleted)
    }
}

public struct HubHeartbeat: Codable, Sendable, Equatable {
    public var node: String, instance: String, url: String, base: String
    public var baseIdentity: BaseIdentity
    public var adapters: HubAdapters
    public var queueDepth: Int
    public var load: HubLoad
    public var job: HubNodeJob?
    /// "uli-node" for the standalone node, "darkbloom-provider" for the node hosted in the provider (design 0009, D8).
    public var kind: String

    public init(
        node: String, instance: String, url: String, base: String, baseIdentity: BaseIdentity,
        adapters: HubAdapters, queueDepth: Int, load: HubLoad, job: HubNodeJob?, kind: String = "uli-node"
    ) {
        self.kind = kind
        self.node = node
        self.instance = instance
        self.url = url
        self.base = base
        self.baseIdentity = baseIdentity
        self.adapters = adapters
        self.queueDepth = queueDepth
        self.load = load
        self.job = job
    }
}

public struct HubJobConfig: Codable, Sendable, Equatable {
    public var epochs: Int, decayEpochs: Int
    public var learningRate: Double
    public var seed: UInt64
    public var rank: Int
    public var scale: Double
    public var accumulation: Int, maxTokens: Int, checkpointEvery: Int

    public init(
        epochs: Int, decayEpochs: Int, learningRate: Double, seed: UInt64, rank: Int, scale: Double,
        accumulation: Int, maxTokens: Int, checkpointEvery: Int
    ) {
        self.epochs = epochs
        self.decayEpochs = decayEpochs
        self.learningRate = learningRate
        self.seed = seed
        self.rank = rank
        self.scale = scale
        self.accumulation = accumulation
        self.maxTokens = maxTokens
        self.checkpointEvery = checkpointEvery
    }
}

extension HubJobConfig {
    public var trainingConfig: TrainingConfig {
        TrainingConfig(
            maxTokens: maxTokens, accumulation: accumulation, learningRate: Float(learningRate),
            seed: seed, epochs: epochs, decayEpochs: decayEpochs)
    }

    public var adapterConfig: AdapterConfig {
        AdapterConfig(rank: rank, scale: Float(scale))
    }
}

public struct HubDatasetRef: Codable, Sendable, Equatable {
    public var sha256: String
    public var bytes: Int64
    public var rows: Int

    public init(sha256: String, bytes: Int64, rows: Int) {
        self.sha256 = sha256
        self.bytes = bytes
        self.rows = rows
    }
}

public struct HubCheckpointRef: Codable, Sendable, Equatable {
    public var sha256: String
    public var bytes: Int64
    public var updates: Int, microSteps: Int

    public init(sha256: String, bytes: Int64, updates: Int, microSteps: Int) {
        self.sha256 = sha256
        self.bytes = bytes
        self.updates = updates
        self.microSteps = microSteps
    }
}

public struct HubAssignment: Codable, Sendable, Equatable {
    public var id: String, name: String, base: String
    public var config: HubJobConfig
    public var dataset: HubDatasetRef
    public var checkpoint: HubCheckpointRef?

    public init(
        id: String, name: String, base: String, config: HubJobConfig, dataset: HubDatasetRef,
        checkpoint: HubCheckpointRef?
    ) {
        self.id = id
        self.name = name
        self.base = base
        self.config = config
        self.dataset = dataset
        self.checkpoint = checkpoint
    }
}

public struct HubHeartbeatReply: Codable, Sendable, Equatable {
    public var assign: HubAssignment?
    public var cancel: [String]

    public init(assign: HubAssignment?, cancel: [String]) {
        self.assign = assign
        self.cancel = cancel
    }
}
