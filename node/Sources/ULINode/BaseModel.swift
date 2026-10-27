// Track I2. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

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
