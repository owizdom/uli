// A tiny random Qwen3.5 text model and helpers shared by the ULINodeTests suites.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
import ULINode

/// Root suite. Every suite nests under it so the whole target runs serially:
/// the tests share MLX's global random state and one GPU.
@Suite("ULINode", .serialized)
struct NodeSuite {}

/// Bytes are tokens, which fits the 256-entry vocabulary of the tiny model.
struct ByteTokenizer: Tokenizer {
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
        messages.flatMap { ($0["content"] as? String).map(encode(text:)) ?? [] }
    }
}

enum Tiny {
    /// Four layers: three gated-delta and one full-attention. Key head dim 32,
    /// so eval mode takes the Metal kernel. All Linear input dims are 128, a
    /// multiple of the quantization group size 64.
    static let configJSON = """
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

    /// A fresh 4-bit, group-64 tiny model in eval mode, random weights from `seed`.
    static func makeBase(seed: UInt64 = 7) throws -> BaseModel {
        MLXRandom.seed(seed)
        let config = try JSONDecoder().decode(
            Qwen35TextConfiguration.self, from: Data(configJSON.utf8))
        let model = Qwen35TextModel(config)
        quantize(model: model, groupSize: 64, bits: 4)
        try model.prepare()
        model.train(false)
        eval(model)
        return BaseModel(model: model, tokenizer: ByteTokenizer())
    }

    static func module(_ base: BaseModel) -> Module { base.model as Module }

    static func prompt(_ i: Int, count: Int = 12) -> [Int] {
        (0 ..< count).map { (i * 31 + $0 * 7) % 200 + 3 }
    }

    static func examples(_ n: Int) -> [TrainingExample] {
        (0 ..< n).map { TrainingExample(prompt: "q\($0)?", completion: "a\($0 * 3)") }
    }

    /// Full-sequence logits, graph built now and left lazy.
    static func lazyLogits(_ base: BaseModel, _ tokens: [Int]) -> MLXArray {
        base.model(MLXArray(tokens)[.newAxis], cache: nil)
    }

    static func logits(_ base: BaseModel, _ tokens: [Int]) -> MLXArray {
        let out = lazyLogits(base, tokens)
        eval(out)
        return out
    }

    /// Evaluated copies of every parameter, keyed by module path.
    static func snapshot(_ module: Module) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value) in module.parameters().flattened() { out[key] = value + 0 }
        eval(Array(out.values))
        return out
    }

    static func snapshot(_ arrays: [String: MLXArray]) -> [String: MLXArray] {
        let out = arrays.mapValues { $0 + 0 }
        eval(Array(out.values))
        return out
    }

    static func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && a.dtype == b.dtype && (a .== b).all().item(Bool.self)
    }

    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    static func isFinite(_ a: MLXArray) -> Bool {
        let v = a.asType(.float32)
        return (v - v).max().item(Float.self) == 0
    }

    static func nbytes(_ arrays: some Collection<MLXArray>) -> Int {
        arrays.reduce(0) { $0 + $1.nbytes }
    }

    /// Target projection modules by path, for the paths that exist in this model.
    static func targetModules(_ base: BaseModel, targets: [String] = AdapterConfig.v1Targets)
        -> [String: Module]
    {
        var wanted: Set<String> = []
        for layer in 0 ..< 4 { for t in targets { wanted.insert("model.layers.\(layer).\(t)") } }
        var found: [String: Module] = [:]
        for (path, m) in module(base).namedModules() where wanted.contains(path) { found[path] = m }
        return found
    }

    static func waitUntil(timeout: Double = 120, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        return condition()
    }

    static func withScheduler<T>(
        base: BaseModel, bank: AdapterBank, _ body: (Scheduler) async throws -> T
    ) async throws -> T {
        let scheduler = Scheduler(base: base, bank: bank)
        scheduler.start()
        do {
            let result = try await body(scheduler)
            await scheduler.stop()
            return result
        } catch {
            await scheduler.stop()
            throw error
        }
    }

    static func run(_ scheduler: Scheduler, _ request: InferenceRequest) async throws -> Completion {
        try await scheduler.submit(request).value()
    }
}
