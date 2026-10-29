// Helpers for the M1 acceptance tests on the real artifact (design 0004 section 11.4).
// A reference EngineV2 is built here from the package's public API, with no uli layers,
// so A4 compares the node against upstream LoRA and nothing of uli's own.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
import ULINode

enum V2 {
    static let adapterX = AdapterID("x")
    static let adapterY = AdapterID("y")

    /// Identity the tests give the store. The store only compares it with the sidecar it wrote.
    static let identity = BaseIdentity(
        artifact: "EigenLabs/Qwen3.5-9B-MLX-4bit-mtp", revision: "556dcba57d",
        weightHash: "acceptance-v2")

    /// `$ULI_A4_ADAPTER_X`, else `runs/2026-10-28-a1-learning-2ac7bfcb.adapter.safetensors`
    /// under the repo root (four levels above this file: tests dir, node, repo).
    static func adapterXURL() -> URL {
        if let env = ProcessInfo.processInfo.environment["ULI_A4_ADAPTER_X"], !env.isEmpty {
            return URL(fileURLWithPath: env)
        }
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        return root.appendingPathComponent(
            "runs/2026-10-28-a1-learning-2ac7bfcb.adapter.safetensors")
    }

    static func makeWorkDirectory(_ name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("uli-\(name)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    /// Adapter Y: `create(seed: 4)`, then `lora_b` uniform in plus or minus 0.002 keyed by
    /// seed 5 (one split key per array, in sorted name order), then saved into the store.
    static func makeY(bank: AdapterBank, store: AdapterStore, work: URL) throws {
        let config = AdapterConfig()
        try bank.create(adapterY, config: config, seed: 4)
        let params = try bank.parameters(of: adapterY)
        let names = params.keys.filter { $0.hasSuffix(".lora_b") }.sorted()
        guard !names.isEmpty else { throw ULIError.invalidConfig("adapter Y has no lora_b arrays") }
        let keys = MLXRandom.split(key: MLXRandom.key(5), into: names.count)
        var arrays = params
        for (name, key) in zip(names, keys) {
            arrays[name] = MLXRandom.uniform(
                low: -0.002, high: 0.002, params[name]!.shape, key: key)
        }
        eval(Array(arrays.values))
        let file = work.appendingPathComponent("y.safetensors")
        try MLX.save(arrays: arrays, url: file)
        try bank.load(adapterY, from: file, config: config)
        try store.save(adapterY, config: config)
    }

    static func makeStore(base: BaseModel, bank: AdapterBank, work: URL) throws -> AdapterStore {
        try AdapterStore(
            directory: work.appendingPathComponent("store"), bank: bank, base: identity)
    }

    /// Starts an `EngineScheduler` on the live gate, runs `body`, always stops it.
    static func withEngine<T>(
        base: BaseModel, bank: AdapterBank, store: AdapterStore?,
        config: EngineSchedulerConfig = .init(),
        _ body: (EngineScheduler) async throws -> T
    ) async throws -> T {
        let scheduler = try EngineScheduler(
            base: base, bank: bank, store: store, config: config, gate: .live())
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

    /// Submits every request before awaiting any, so they are in flight together.
    static func submitAll(_ scheduler: EngineScheduler, _ requests: [InferenceRequest])
        async throws -> [UInt64: [Int]]
    {
        let handles = requests.map { ($0.id, scheduler.submit($0)) }
        var out: [UInt64: [Int]] = [:]
        for (id, handle) in handles { out[id] = try await handle.value().tokens }
        return out
    }

    static func firstDifference(_ a: [Int], _ b: [Int], prefix: Int = 64) -> Int? {
        let x = Array(a.prefix(prefix)), y = Array(b.prefix(prefix))
        for i in 0 ..< min(x.count, y.count) where x[i] != y[i] { return i }
        return x.count == y.count ? nil : min(x.count, y.count)
    }

    // MARK: Reference engine

    struct ReferenceStep: Sendable {
        var token: Int
        /// Top-1 minus top-2 logprob, nil when fewer than two were reported.
        var gap: Float?
    }

    struct ReferenceRun: Sendable {
        var tokens: [Int]
        var steps: [ReferenceStep]
    }

    /// An upstream `EngineV2` over `base`, one request at a time, contiguous KV, no prefix cache.
    static func makeReferenceEngine(base: BaseModel) throws -> EngineV2 {
        guard let model = base.model as? Qwen35Model else {
            throw ULIError.invalidConfig("reference engine needs a Qwen35Model")
        }
        let kinds = model.cbv2LayerKinds
        let caches = try model.newCacheV2 {
            (index: Int, kind: CBv2LayerKind) -> any CBv2AttendingLayerCache in
            CBv2LayerCache(layerIndex: index, kind: kind)
        }
        return EngineV2(
            model: CBv2SteppableLanguageModelAdapter(model),
            layerKinds: kinds,
            backend: CBv2ContiguousKVBackend(
                config: .init(bytesCapacity: 768 << 20, kvDType: .bfloat16)),
            cacheProvider: CBv2LayerCacheBank(caches: caches),
            sampler: CBv2DefaultSampler(),
            detokenizerFactory: CBv2TextDetokenizerFactory(tokenizer: base.tokenizer),
            schedulerConfig: CBv2SchedulerConfig(
                maxConcurrentRequests: 1, maxBatchedTokensPerStep: 2048,
                prefillChunkSize: 512, maxWaiting: 64, enablePrefixCache: false))
    }

    /// Runs each request alone on the reference engine, greedy, with top-2 logprobs.
    static func runReference(engine: EngineV2, _ requests: [InferenceRequest]) async throws
        -> [UInt64: ReferenceRun]
    {
        var out: [UInt64: ReferenceRun] = [:]
        for r in requests {
            let request = CBv2Request(
                id: CBv2RequestID(r.id), promptTokens: r.promptTokens,
                sampling: CBv2SamplingParams(temperature: 0, topLogprobs: 2),
                maxTokens: r.maxTokens, stopTokens: [], prefixCacheEnabled: false)
            var run = ReferenceRun(tokens: [], steps: [])
            for await event in try engine.submit(request) {
                guard case .delta(_, let tokens, let logprobs) = event else { continue }
                run.tokens += tokens
                for lp in logprobs ?? [] {
                    let top = lp.topLogprobs
                    run.steps.append(
                        ReferenceStep(
                            token: lp.token,
                            gap: top.count >= 2 ? top[0].logprob - top[1].logprob : nil))
                }
            }
            out[r.id] = run
        }
        return out
    }
}
