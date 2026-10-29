// Track C2 stub, added for T9 (design 0004 section 6): uli's engine behind MLXLMServer.
// Track F15 implements it.

import MLXLMServer
import ULINode

final class NodeEngine: MLXServerEngine, @unchecked Sendable {
    init(scheduler: EngineScheduler, store: AdapterStore, base: BaseModel, baseID: String) {}

    func availableModels() async throws -> [MLXServerModel] {
        throw ULIError.unimplemented("NodeEngine.availableModels")
    }

    func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        throw ULIError.unimplemented("NodeEngine.streamChatCompletion")
    }

    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        throw ULIError.unimplemented("NodeEngine.tokenize")
    }

    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        throw ULIError.unimplemented("NodeEngine.detokenize")
    }

    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        throw ULIError.unimplemented("NodeEngine.applyTemplate")
    }
}
