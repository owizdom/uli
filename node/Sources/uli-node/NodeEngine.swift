// uli's engine behind MLXLMServer (design 0004 section 6): `MLXServerEngine` over
// `EngineScheduler.stream`.

import CryptoKit
import Foundation
import Hummingbird
import MLXLMCommon
import MLXLMServer
import ULINode

/// A refusal with an HTTP status, in the OpenAI error shape.
struct NodeHTTPError: Error, HTTPResponseError, CustomStringConvertible {
    var status: HTTPResponse.Status
    var message: String
    var code: String

    var description: String { message }

    func response(from request: Request, context: some RequestContext) throws -> Response {
        var response = try context.responseEncoder.encode(
            OpenAIErrorResponse(message: message, type: "invalid_request_error", code: code),
            from: request, context: context)
        response.status = status
        return response
    }

    /// Maps what the scheduler and the store throw onto the statuses of design 0004 section 6.
    static func from(_ error: Error) -> Error {
        guard let uli = error as? ULIError else { return error }
        switch uli {
        case .unknownAdapter(let id):
            return NodeHTTPError(
                status: .notFound, message: "adapter '\(id)' is not stored", code: "adapter_not_found")
        case .invalidAdapterID(let id):
            return NodeHTTPError(
                status: .badRequest, message: "'\(id)' is not a valid adapter id",
                code: "invalid_adapter_id")
        case .adapterNotServable(let id):
            return NodeHTTPError(
                status: .conflict, message: "adapter '\(id)' is being trained and cannot be served",
                code: "adapter_training")
        case .adapterRowMismatch:
            return NodeHTTPError(
                status: .conflict, message: "adapter requests are disabled after an engine fault",
                code: "adapters_disabled")
        case .adapterCacheFull, .engineRefused:
            return NodeHTTPError(
                status: .tooManyRequests, message: "the engine is at capacity, retry later",
                code: "engine_capacity")
        case .stopped:
            return NodeHTTPError(
                status: .serviceUnavailable, message: "the node is shutting down", code: "stopped")
        default:
            return error
        }
    }
}

final class NodeEngine: MLXServerEngine, @unchecked Sendable {
    private let scheduler: EngineScheduler
    private let store: AdapterStore
    private let base: BaseModel
    private let baseID: String
    private let stopTokens: Set<Int>
    private let hub: (any HubTransport)?
    private let meter: RequestMeter
    private let fetches = FetchGate()
    private let lock = NSLock()
    private var nextID: UInt64 = 1 << 41

    init(
        scheduler: EngineScheduler, store: AdapterStore, base: BaseModel, baseID: String,
        hub: (any HubTransport)? = nil, meter: RequestMeter = RequestMeter()
    ) {
        self.hub = hub
        self.meter = meter
        self.scheduler = scheduler
        self.store = store
        self.base = base
        self.baseID = baseID
        // End-of-turn ids, kept only when the tokenizer maps the id back to the same token.
        var stops: Set<Int> = []
        for token in ["<|im_end|>", "<|endoftext|>"] {
            if let id = base.tokenizer.convertTokenToId(token),
                base.tokenizer.convertIdToToken(id) == token
            {
                stops.insert(id)
            }
        }
        self.stopTokens = stops
    }

    // MARK: Naming

    /// `<base-id>` or `<base-id>:<adapter-id>`. Unknown base 404, invalid adapter id 400. With a
    /// hub, an adapter the store lacks is fetched first.
    private func resolve(_ model: String?) async throws -> AdapterID? {
        guard let model else {
            throw NodeHTTPError(status: .badRequest, message: "model is required", code: "missing_model")
        }
        let parts = model.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
        guard parts.first.map(String.init) == baseID else {
            throw NodeHTTPError(
                status: .notFound, message: "model '\(model)' is not served here",
                code: "model_not_found")
        }
        guard parts.count == 2 else { return nil }
        let adapter = try NodeHTTPError.mapped { try AdapterStore.validate(String(parts[1])) }
        if !store.storedIDs.contains(adapter) {
            guard let hub else { throw NodeHTTPError.from(ULIError.unknownAdapter(adapter)) }
            try await fetch(adapter, from: hub)
        }
        return adapter
    }

    /// Downloads the adapter into the store, one fetch at a time. A request that waited finds
    /// the adapter stored and fetches nothing.
    private func fetch(_ adapter: AdapterID, from hub: any HubTransport) async throws {
        await fetches.enter()
        do {
            try await fetchWhileHeld(adapter, from: hub)
        } catch {
            await fetches.leave()
            throw error
        }
        await fetches.leave()
    }

    private func fetchWhileHeld(_ adapter: AdapterID, from hub: any HubTransport) async throws {
        if store.storedIDs.contains(adapter) { return }
        let file = FileManager.default.temporaryDirectory
            .appendingPathComponent("uli-fetch-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: file) }
        func failed(_ reason: String) -> NodeHTTPError {
            NodeHTTPError(
                status: .badGateway, message: "fetching adapter '\(adapter)' failed: \(reason)",
                code: "adapter_fetch_failed")
        }
        let info: HubAdapterInfo?
        do {
            info = try await hub.fetchAdapter(adapter.raw, to: file)
        } catch {
            throw failed("\(error)")
        }
        guard let info else { throw NodeHTTPError.from(ULIError.unknownAdapter(adapter)) }
        let digest = SHA256.hash(data: try Data(contentsOf: file, options: .mappedIfSafe))
        guard digest.map({ String(format: "%02x", $0) }).joined() == info.sha256 else {
            throw failed("the bytes do not hash to the hub's sha256")
        }
        let store = self.store
        do {
            try await scheduler.runOnIdle {
                try store.importFile(
                    file, id: adapter, config: AdapterConfig(rank: info.rank, scale: info.scale),
                    origin: .hub)
            }
        } catch {
            throw failed("\(error)")
        }
    }

    private func newID() -> UInt64 {
        lock.withLock {
            nextID += 1
            return nextID
        }
    }

    // MARK: MLXServerEngine

    func availableModels() async throws -> [MLXServerModel] {
        [MLXServerModel(id: baseID)]
            + store.storedIDs.map { MLXServerModel(id: "\(baseID):\($0.raw)") }
    }

    func streamChatCompletion(
        request: OpenAIChatCompletionRequest
    ) async throws -> AsyncThrowingStream<MLXServerGenerationEvent, Error> {
        let adapter = try await resolve(request.model)
        if request.tools?.isEmpty == false {
            throw NodeHTTPError(
                status: .badRequest, message: "tools are not supported", code: "tools_unsupported")
        }
        if request.messages.contains(where: { $0.content.hasMedia }) {
            throw NodeHTTPError(
                status: .badRequest, message: "image, video and audio content is not supported",
                code: "media_unsupported")
        }
        if let stop = request.stop, !stop.isEmpty {
            throw NodeHTTPError(
                status: .badRequest, message: "stop strings are not supported", code: "stop_unsupported")
        }
        if request.seed != nil, (request.temperature ?? 0) > 0 {
            throw NodeHTTPError(
                status: .badRequest, message: "seed is not supported for sampled requests",
                code: "seed_unsupported")
        }
        let prompt = try renderPrompt(request.messages)
        let inference = InferenceRequest(
            id: newID(), promptTokens: prompt, maxTokens: request.maxTokens ?? 256,
            adapter: adapter, stopTokens: stopTokens,
            temperature: request.temperature ?? 0, topP: request.topP ?? 1)

        // Wait for the first event so a refusal (a training conflict, a full engine) answers with
        // its own status instead of a 200 stream that fails.
        let source = Box(scheduler.stream(inference).makeAsyncIterator())
        let first: GenerationEvent?
        do {
            first = try await source.value.next()
        } catch {
            throw NodeHTTPError.from(error)
        }
        let id = inference.id
        let scheduler = self.scheduler
        let meter = self.meter
        let promptCount = prompt.count
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    var event = first
                    while let current = event {
                        switch current {
                        case .delta(_, let text):
                            continuation.yield(.content(text))
                        case .finished(let completion, let reason):
                            meter.record(now: Double(DispatchTime.now().uptimeNanoseconds) / 1e9)
                            continuation.yield(.info(Self.info(completion, reason, promptCount)))
                        }
                        event = try await source.value.next()
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: NodeHTTPError.from(error))
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
                scheduler.cancel(id)
            }
        }
    }

    private static func info(_ c: Completion, _ reason: String, _ promptTokens: Int)
        -> ServerGenerationInfo
    {
        let nanos = 1e-9
        return ServerGenerationInfo(
            promptTokens: promptTokens, completionTokens: c.tokens.count,
            promptTime: Double(c.firstTokenNanos &- c.enqueuedNanos) * nanos,
            generationTime: Double(c.finishedNanos &- c.firstTokenNanos) * nanos,
            stopReason: reason)
    }

    /// The base tokenizer's chat template, thinking off as in the adapter training prompts.
    private func renderPrompt(_ messages: [OpenAIChatMessage]) throws -> [Int] {
        let rendered: [[String: any Sendable]] = messages.map {
            ["role": $0.role.rawValue, "content": $0.textContent]
        }
        return try base.tokenizer.applyChatTemplate(
            messages: rendered, tools: nil, additionalContext: ["enable_thinking": false])
    }

    func tokenize(_ request: TokenizeRequest) async throws -> TokenizeResponse {
        TokenizeResponse(
            tokens: base.tokenizer.encode(
                text: request.prompt, addSpecialTokens: request.addSpecialTokens ?? true))
    }

    func detokenize(_ request: DetokenizeRequest) async throws -> DetokenizeResponse {
        DetokenizeResponse(
            text: base.tokenizer.decode(
                tokenIds: request.tokens, skipSpecialTokens: request.skipSpecialTokens ?? false))
    }

    func applyTemplate(_ request: ApplyTemplateRequest) async throws -> TokenizeResponse {
        if request.tools?.isEmpty == false {
            throw NodeHTTPError(
                status: .badRequest, message: "tools are not supported", code: "tools_unsupported")
        }
        return TokenizeResponse(tokens: try renderPrompt(request.messages))
    }
}

/// Lets one task at a time through.
private actor FetchGate {
    private var busy = false
    private var waiting: [CheckedContinuation<Void, Never>] = []

    func enter() async {
        if busy {
            await withCheckedContinuation { waiting.append($0) }
        } else {
            busy = true
        }
    }

    func leave() {
        if waiting.isEmpty {
            busy = false
        } else {
            waiting.removeFirst().resume()
        }
    }
}

/// Holds a non-Sendable async iterator that one task at a time advances.
private final class Box<T>: @unchecked Sendable {
    var value: T
    init(_ value: T) { self.value = value }
}

extension NodeHTTPError {
    static func mapped<T>(_ body: () throws -> T) throws -> T {
        do { return try body() } catch { throw from(error) }
    }
}
