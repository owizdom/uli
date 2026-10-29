// Acceptance tests N33 to N38, design 0004 section 11.5: the uli-node HTTP surface,
// in process (Hummingbird's `.router` test mode, no socket) over a tiny base.
//
// Assumed symbols, not named by design 0004 section 10 (listed in the T9 report):
//   module `uli_node` (the executable target, imported with @testable):
//     NodeOptions.parse(_ arguments: [String]) throws -> NodeOptions, with `host: String`
//     NodeEngine: MLXServerEngine, init(scheduler: EngineScheduler, store: AdapterStore,
//                                       base: BaseModel, baseID: String)
//   test dependencies this target must declare: MLXLMServer, Hummingbird, HummingbirdTesting
//   and the executable target "uli-node".
// Everything else is the design's section 10 contract.

import Foundation
import Hummingbird
import HummingbirdTesting
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
import ULINode

@testable import MLXLMServer
@testable import uli_node

/// Bytes are tokens, which fits the 256-entry vocabulary of the tiny model.
/// The chat template concatenates message contents.
private struct ByteTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map { Int($0) } }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.map { UInt8(truncatingIfNeeded: $0) }, as: UTF8.self)
    }
    func convertTokenToId(_ token: String) -> Int? { token.utf8.first.map { Int($0) } }
    func convertIdToToken(_ id: Int) -> String? { String(decoding: [UInt8(truncatingIfNeeded: id)], as: UTF8.self) }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        messages.flatMap { ($0["content"] as? String).map { encode(text: $0, addSpecialTokens: false) } ?? [] }
    }
}

private let tinyConfigJSON = """
    {
      "model_type": "qwen3_5_text",
      "hidden_size": 128,
      "num_hidden_layers": 4,
      "intermediate_size": 256,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      "head_dim": 32,
      "linear_num_value_heads": 4,
      "linear_num_key_heads": 2,
      "linear_key_head_dim": 32,
      "linear_value_head_dim": 32,
      "linear_conv_kernel_dim": 4,
      "rms_norm_eps": 1e-6,
      "vocab_size": 256,
      "full_attention_interval": 4,
      "tie_word_embeddings": false
    }
    """

private func makeTinyBase(seed: UInt64 = 7) throws -> BaseModel {
    MLXRandom.seed(seed)
    let config = try JSONDecoder().decode(Qwen35TextConfiguration.self, from: Data(tinyConfigJSON.utf8))
    let model = Qwen35TextModel(config)
    quantize(model: model, groupSize: 64, bits: 4)
    try model.prepare()
    model.train(false)
    eval(model)
    return BaseModel(model: model, tokenizer: ByteTokenizer())
}

/// A tiny base with base id `tiny`, adapter `x` stored, adapter `t` stored and
/// attached to a trainer, behind the node's engine.
private final class Fixture: @unchecked Sendable {
    let base: BaseModel
    let bank: AdapterBank
    let store: AdapterStore
    let scheduler: EngineScheduler
    let engine: NodeEngine
    let directory: URL
    let x = AdapterID("x")
    let trainerAdapter = AdapterID("t")

    init() throws {
        base = try makeTinyBase()
        bank = try AdapterBank(base: base)
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("uli-http-tests-\(UUID().uuidString)")
        store = try AdapterStore(
            directory: directory, bank: bank,
            base: BaseIdentity(artifact: "tiny", revision: "test", weightHash: "seed7"))
        let config = AdapterConfig(rank: 4, scale: 10)
        try bank.create(x, config: config, seed: 11)
        try store.save(x, config: config)
        try bank.create(trainerAdapter, config: config, seed: 12)
        try store.save(trainerAdapter, config: config)
        let gate = TrainingGate(
            now: { 0 },
            read: {
                .init(mlxActive: 0, mlxLimit: 1 << 40, pressure: 1, freeBytes: 8 << 30, swapouts: 0)
            })
        scheduler = try EngineScheduler(
            base: base, bank: bank, store: store,
            config: .init(kvBytes: 64 << 20, prefillChunkSize: 16), gate: gate)
        scheduler.start()
        engine = NodeEngine(scheduler: scheduler, store: store, base: base, baseID: "tiny")
    }

    func attachTrainer() throws {
        let trainer = try Trainer(
            base: base, bank: bank, adapter: trainerAdapter,
            examples: (0 ..< 8).map { TrainingExample(prompt: "q\($0)?", completion: "a\($0 * 3)") },
            config: TrainingConfig(maxTokens: 64, accumulation: 2, seed: 0, epochs: 1000))
        scheduler.attach(trainer)
    }

    func close() async {
        await scheduler.stop()
        try? FileManager.default.removeItem(at: directory)
    }

    func application() -> some ApplicationProtocol {
        MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: engine), host: "127.0.0.1", port: 0)
    }

    /// The text `EngineScheduler.stream` yields for the same templated prompt.
    func streamedText(
        message: String, adapter: AdapterID?, maxTokens: Int
    ) async throws -> String {
        let prompt = try base.tokenizer.applyChatTemplate(
            messages: [["role": "user", "content": message]], tools: nil, additionalContext: nil)
        let request = InferenceRequest(
            id: 1 << 40, promptTokens: prompt, maxTokens: maxTokens, adapter: adapter)
        var text = ""
        for try await event in scheduler.stream(request) {
            if case .delta(_, let piece) = event { text += piece }
        }
        return text
    }
}

private func chatBody(model: String, extra: String = "", maxTokens: Int = 8) -> ByteBuffer {
    ByteBuffer(
        string: #"{"model":"\#(model)","messages":[{"role":"user","content":"hello tiny"}],"max_tokens":\#(maxTokens)\#(extra)}"#)
}

private func withFixture(_ body: (Fixture) async throws -> Void) async throws {
    let fixture = try Fixture()
    do {
        try await body(fixture)
        await fixture.close()
    } catch {
        await fixture.close()
        throw error
    }
}

@Suite("NodeHTTP", .serialized)
struct NodeHTTPTests {
    @Test("N33_chatCompletionOnBase")
    func n33() async throws {
        try await withFixture { fixture in
            try await fixture.application().test(.router) { client in
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post,
                    headers: [.contentType: "application/json"], body: chatBody(model: "tiny")
                ) { response in
                    #expect(response.status == .ok)
                    let json = try #require(
                        try JSONSerialization.jsonObject(with: Data(response.body.readableBytesView)) as? [String: Any])
                    let choices = try #require(json["choices"] as? [[String: Any]])
                    #expect(choices.count == 1)
                    let usage = try #require(json["usage"] as? [String: Any])
                    let completion = try #require(usage["completion_tokens"] as? Int)
                    #expect(completion >= 1 && completion <= 8)
                }
            }
        }
    }

    @Test("N34_adapterModelEqualsDirectStreamWithAdapter")
    func n34() async throws {
        try await withFixture { fixture in
            let expected = try await fixture.streamedText(
                message: "hello tiny", adapter: fixture.x, maxTokens: 8)
            #expect(!expected.isEmpty)
            try await fixture.application().test(.router) { client in
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post,
                    headers: [.contentType: "application/json"], body: chatBody(model: "tiny:x")
                ) { response in
                    #expect(response.status == .ok)
                    let json = try #require(
                        try JSONSerialization.jsonObject(with: Data(response.body.readableBytesView)) as? [String: Any])
                    let choices = try #require(json["choices"] as? [[String: Any]])
                    let message = try #require(choices.first?["message"] as? [String: Any])
                    #expect(message["content"] as? String == expected)
                }
            }
        }
    }

    @Test("N35_unknownAndInvalidModelNames")
    func n35() async throws {
        try await withFixture { fixture in
            try await fixture.application().test(.router) { client in
                for (model, status) in [
                    ("tiny:nope", HTTPResponse.Status.notFound),
                    ("other", .notFound),
                    ("tiny:A/../b", .badRequest),
                ] {
                    try await client.execute(
                        uri: "/v1/chat/completions", method: .post,
                        headers: [.contentType: "application/json"], body: chatBody(model: model)
                    ) { response in
                        #expect(response.status == status, "model \(model)")
                    }
                }
            }
        }
    }

    @Test("N36_streamEndsWithDone")
    func n36() async throws {
        try await withFixture { fixture in
            try await fixture.application().test(.router) { client in
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post,
                    headers: [.contentType: "application/json"],
                    body: chatBody(model: "tiny", extra: #","stream":true"#)
                ) { response in
                    #expect(response.status == .ok)
                    let text = String(buffer: response.body)
                    let dataLines = text.split(separator: "\n").filter { $0.hasPrefix("data:") }
                    #expect(dataLines.count >= 2, "at least one chunk and the terminator")
                    #expect(dataLines.last.map { $0.trimmingCharacters(in: .whitespaces) } == "data: [DONE]")
                    for line in dataLines.dropLast() {
                        let payload = line.dropFirst("data:".count).trimmingCharacters(in: .whitespaces)
                        #expect(
                            (try? JSONSerialization.jsonObject(with: Data(payload.utf8))) != nil,
                            "chunk is JSON: \(payload)")
                    }
                }
            }
        }
    }

    @Test("N37_toolsRefusedAndTrainerAdapterConflicts")
    func n37() async throws {
        try await withFixture { fixture in
            try fixture.attachTrainer()
            let tools =
                #","tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{}}}}]"#
            try await fixture.application().test(.router) { client in
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post,
                    headers: [.contentType: "application/json"],
                    body: chatBody(model: "tiny", extra: tools)
                ) { response in
                    #expect(response.status == .badRequest)
                }
                try await client.execute(
                    uri: "/v1/chat/completions", method: .post,
                    headers: [.contentType: "application/json"], body: chatBody(model: "tiny:t")
                ) { response in
                    #expect(response.status == .conflict)
                }
            }
        }
    }

    @Test("N38_defaultHostIsLoopback")
    func n38() throws {
        let options = try NodeOptions.parse([])
        #expect(options.host == "127.0.0.1")
    }
}
