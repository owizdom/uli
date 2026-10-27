// Track I3. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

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
