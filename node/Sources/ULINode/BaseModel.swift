// Track I2. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
#if canImport(Tokenizers)
import MLXHuggingFace
import Tokenizers
#endif
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// The resident base model and its tokenizer. Loaded once per node.
public final class BaseModel: @unchecked Sendable {
    public let model: any LLMModel
    public let tokenizer: any MLXLMCommon.Tokenizer

    public init(model: any LLMModel, tokenizer: any MLXLMCommon.Tokenizer) {
        self.model = model
        self.tokenizer = tokenizer
    }

    /// Loads a Qwen3.5 MLX artifact through `LLMModelFactory`, never the VLM
    /// factory (wave 0 report, Q3).
    public static func load(directory: URL) async throws -> BaseModel {
        #if canImport(Tokenizers)
        let container = try await LLMModelFactory.shared.loadContainer(
            from: directory, using: #huggingFaceTokenizerLoader())
        let loaded: BaseModel = try await container.perform { context in
            guard let model = context.model as? any LLMModel else {
                throw ULIError.invalidConfig("BaseModel.load: \(directory.path) is not an LLM")
            }
            (model as Module).train(false)
            eval(model as Module)
            return BaseModel(model: model, tokenizer: context.tokenizer)
        }
        return loaded
        #else
        // The #huggingFaceTokenizerLoader macro expands to code that imports
        // Tokenizers (swift-transformers). node/Package.swift must list that
        // product on the ULINode target; until it does, loading is unavailable.
        throw ULIError.invalidConfig("BaseModel.load: ULINode does not link Tokenizers")
        #endif
    }
}
