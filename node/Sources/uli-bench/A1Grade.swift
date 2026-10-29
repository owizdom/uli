// a1-grade: grade a saved adapter on EngineV2 (design 0004 section 8.1, A1).
// The 500 held-out rows go in windows of 8: the base with the label list, then the adapter,
// named `banking77`, with the query only.

import Foundation
import MLX
import ULIMeasure
import ULINode

func runA1Grade(ctx: RunContext) async throws -> Int32 {
    guard let adapterFile = ctx.args.adapter else { throw BenchError(BenchArgs.usage) }
    let data = try Banking77.load(ctx.args.data)
    let base = try await BaseModel.load(directory: ctx.args.model)
    let prompts = A1Prompts(tokenizer: base.tokenizer, labels: data.labels)
    let bank = try AdapterBank(base: base)

    // The store holds the adapter under the name the requests use. Its directory is scratch.
    let work = FileManager.default.temporaryDirectory.appendingPathComponent("uli-a1-grade-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: work) }
    let identity = BaseIdentity(
        artifact: ctx.pre.model.directory, revision: ctx.pre.model.revision ?? "unknown",
        weightHash: ctx.pre.model.weightHash)
    let store = try AdapterStore(directory: work, bank: bank, base: identity)
    let adapter = AdapterID("banking77")
    let adapterSHA = try sha256Hex(fileAt: adapterFile)
    try store.importFile(adapterFile, id: adapter, config: AdapterConfig())

    let scheduler = try ctx.startServing(base: base, bank: bank, store: store)
    ctx.sampler.start()
    let window = 8

    let baseGrade = try await gradePass(
        ctx: ctx, scheduler: scheduler, prompts: prompts, rows: data.heldout, adapter: nil, idBase: 0,
        window: window, promptTokens: prompts.baseTokens)
    print("a1-grade: base accuracy \(baseGrade.accuracy) (\(baseGrade.correct)/\(baseGrade.total))")
    let adapterGrade = try await gradePass(
        ctx: ctx, scheduler: scheduler, prompts: prompts, rows: data.heldout, adapter: adapter, idBase: 1_000_000,
        window: window, promptTokens: prompts.adapterTokens)
    print("a1-grade: adapter accuracy \(adapterGrade.accuracy) (\(adapterGrade.correct)/\(adapterGrade.total))")
    await scheduler.stop()

    let delta = (adapterGrade.accuracy - baseGrade.accuracy) * 100
    let failed = baseGrade.failed + adapterGrade.failed
    let results: [String: JSONNode] = [
        "base_accuracy": .number(baseGrade.accuracy),
        "base_correct": .int(baseGrade.correct),
        "adapter_accuracy": .number(adapterGrade.accuracy),
        "adapter_correct": .int(adapterGrade.correct),
        "heldout_rows": .int(baseGrade.total),
        "delta_points": .number(delta),
        "failed_requests": .int(failed),
        "window": .int(window),
        "adapter_file": .string(adapterFile.lastPathComponent),
        "adapter_sha256": .string(adapterSHA),
        "adapter_name": .string(adapter.raw),
        "prompt_format": prompts.formatSummary(),
        "system": SystemSummary.of(ctx.sampler.currentSamples()).json,
        "base_misses": missesJSON(baseGrade),
        "adapter_misses": missesJSON(adapterGrade),
    ]
    // Spec 0001 section 7, A1: adapter accuracy at least base accuracy plus 15 points.
    let verdicts = [
        Verdict.atLeast("a1_delta_points", value: delta, threshold: 15),
        Verdict.atMost("failed_requests", value: Double(failed), threshold: 0),
    ]
    return try ctx.finish(results: results, verdicts: verdicts)
}
