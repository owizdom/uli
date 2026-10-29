// Design 0005 section 5. The checkpoint holds the adapter arrays, the optimizer moments and the
// counters of a trainer at an update boundary.

import Foundation
import MLX

public struct TrainerCheckpoint: @unchecked Sendable {
    public static let format = "uli-checkpoint"
    public static let version = 1

    public var job: String
    public var microSteps: Int, updates: Int, examples: Int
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

    /// Runs on the training thread only.
    public func write(to url: URL) throws {
        throw ULIError.unimplemented
    }

    public static func read(from url: URL) throws -> TrainerCheckpoint {
        throw ULIError.unimplemented
    }
}
