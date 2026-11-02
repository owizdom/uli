// Design 0005 section 5. The checkpoint holds the adapter arrays, the optimizer moments and the
// counters of a trainer at an update boundary.

import Foundation
import MLX

public struct TrainerCheckpoint: @unchecked Sendable {
    public static let format = "uli-checkpoint"
    public static let version = 1

    public var job: String
    public var microSteps: Int, updates: Int, examples: Int
    /// Tokens trained on so far across the whole job (design 0009, D7). Metadata key `tokens`; a file without it reads as 0.
    public var tokens = 0
    public var config: TrainingConfig
    public var adapter: [String: MLXArray]
    /// Per key: m, v, step, in `innerState()` order.
    public var moments: [String: [MLXArray]]

    public init(
        job: String, microSteps: Int, updates: Int, examples: Int, config: TrainingConfig,
        adapter: [String: MLXArray], moments: [String: [MLXArray]]
    ) {
        self.job = job
        self.microSteps = microSteps
        self.updates = updates
        self.examples = examples
        self.config = config
        self.adapter = adapter
        self.moments = moments
    }

    /// Runs on the training thread only. One safetensors file: `adapter/<key>`, `m/<key>`,
    /// `v/<key>` and `step/<key>` arrays, and the counters and config as metadata.
    public func write(to url: URL) throws {
        var arrays: [String: MLXArray] = [:]
        for (key, array) in adapter { arrays["adapter/" + key] = array }
        for (key, state) in moments {
            guard state.count == 3 else {
                throw ULIError.checkpoint("moments of \(key) hold \(state.count) arrays, expected 3")
            }
            arrays["m/" + key] = state[0]
            arrays["v/" + key] = state[1]
            arrays["step/" + key] = state[2]
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let configJSON = String(decoding: try encoder.encode(config), as: UTF8.self)
        let metadata = [
            "format": Self.format, "version": String(Self.version),
            "microSteps": String(microSteps), "updates": String(updates),
            "examples": String(examples), "config": configJSON, "job": job, "tokens": String(tokens),
        ]
        eval(Array(arrays.values))
        try save(arrays: arrays, metadata: metadata, url: url)
    }

    /// Throws `ULIError.checkpoint` naming the failed check: format, version, a missing or
    /// malformed metadata field, or an array without its partners.
    public static func read(from url: URL) throws -> TrainerCheckpoint {
        let (arrays, metadata) = try loadArraysAndMetadata(url: url)
        guard metadata["format"] == format else {
            throw ULIError.checkpoint("format: expected \(format), got \(metadata["format"] ?? "none")")
        }
        guard metadata["version"] == String(version) else {
            throw ULIError.checkpoint(
                "version: expected \(version), got \(metadata["version"] ?? "none")")
        }
        func number(_ name: String) throws -> Int {
            guard let text = metadata[name], let value = Int(text) else {
                throw ULIError.checkpoint("metadata \(name) is missing or not a number")
            }
            return value
        }
        guard let configText = metadata["config"],
            let config = try? JSONDecoder().decode(TrainingConfig.self, from: Data(configText.utf8))
        else { throw ULIError.checkpoint("metadata config is missing or unreadable") }

        var adapter: [String: MLXArray] = [:]
        var moments: [String: [MLXArray]] = [:]
        for (name, array) in arrays where name.hasPrefix("adapter/") {
            let key = String(name.dropFirst("adapter/".count))
            adapter[key] = array
            let parts = ["m/", "v/", "step/"].map { arrays[$0 + key] }
            if parts.allSatisfy({ $0 != nil }) {
                moments[key] = parts.map { $0! }
            } else if parts.contains(where: { $0 != nil }) {
                throw ULIError.checkpoint("moments of \(key) are incomplete")
            }
        }
        var checkpoint = TrainerCheckpoint(
            job: metadata["job"] ?? "", microSteps: try number("microSteps"),
            updates: try number("updates"), examples: try number("examples"), config: config,
            adapter: adapter, moments: moments)
        checkpoint.tokens = metadata["tokens"].flatMap { Int($0) } ?? 0
        return checkpoint
    }
}
