// Track I1. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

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
