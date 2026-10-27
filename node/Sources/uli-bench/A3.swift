// A3: the base model exists once in memory (design 0002, run a3-memory).

import Foundation
import MLX
import ULIMeasure
import ULINode

private func serve(
    _ ctx: RunContext, _ scheduler: Scheduler, _ prompts: [[Int]], idBase: UInt64
) async throws {
    for (i, p) in prompts.enumerated() {
        let id = idBase + UInt64(i)
        let c = try await scheduler.submit(InferenceRequest(id: id, promptTokens: p, maxTokens: 64)).value()
        recordCompletion(ctx.log, id: id, adapter: nil, tokens: c.tokens.count, c)
    }
}

private func mem() -> (active: Int, peak: Int, cache: Int) {
    (Memory.activeMemory, Memory.peakMemory, Memory.cacheMemory)
}

func runA3(ctx: RunContext) async throws -> Int32 {
    let data = try Banking77.load(ctx.args.data)
    let base = try await BaseModel.load(directory: ctx.args.model)
    let prompts = A1Prompts(tokenizer: base.tokenizer, labels: data.labels)
    let loadPrompts = try fixedLengthPrompts(
        tokenizer: base.tokenizer, rows: data.train, count: 16, tokens: 200, seed: ctx.args.seed)
    let bank = try AdapterBank(base: base)
    let scheduler = Scheduler(base: base, bank: bank)
    scheduler.start()
    ctx.sampler.start()
    let loaded = mem()

    // Serving only: warm up, then measure peak over 8 requests.
    try await serve(ctx, scheduler, Array(loadPrompts.prefix(2)), idBase: 900_000)
    GPU.resetPeakMemory()
    try await serve(ctx, scheduler, Array(loadPrompts.prefix(8)), idBase: 0)
    await sleepSeconds(1)
    let serving = mem()
    ctx.log.append("memory_serving_only", values: ["active": Double(serving.active), "peak": Double(serving.peak)])

    // Serving plus trainer: attach, keep serving until one optimizer update has happened.
    let activeBeforeAttach = Memory.activeMemory
    let adapter = AdapterID("a3")
    try bank.create(adapter, config: AdapterConfig(), seed: ctx.args.seed)
    let adapterBytes = try bank.parameters(of: adapter).values.reduce(0) { $0 + $1.nbytes }
    let trainer = try Trainer(
        base: base, bank: bank, adapter: adapter, examples: try prompts.trainingExamples(data.train),
        config: TrainingConfig(seed: ctx.args.seed, epochs: 10))
    GPU.resetPeakMemory()
    scheduler.attach(trainer)
    let deadline = DispatchTime.now().uptimeNanoseconds + 20 * 60 * 1_000_000_000
    var round: UInt64 = 0
    var timedOut = false
    while trainer.optimizerUpdates < 1 {
        if DispatchTime.now().uptimeNanoseconds > deadline { timedOut = true; break }
        try await serve(ctx, scheduler, Array(loadPrompts.prefix(2)), idBase: 1_000 + round * 10)
        round += 1
        await sleepSeconds(1)
    }
    // Serve a little more after the update so the peak covers steady state.
    if !timedOut { try await serve(ctx, scheduler, Array(loadPrompts.prefix(4)), idBase: 500_000) }
    scheduler.detachJob()
    await sleepSeconds(2)  // let the in-flight micro-step finish before the quiescent reading
    let withTrainer = mem()
    let reports = scheduler.microStepReports
    recordMicroSteps(ctx.log, reports)
    ctx.log.append("memory_with_trainer", values: ["active": Double(withTrainer.active), "peak": Double(withTrainer.peak)])
    await scheduler.stop()

    // Optimizer state: the trainer does not expose its optimizer, so this assumes Adam-style
    // first and second moments of the same size as the adapter (2 x adapter bytes). Recorded
    // as an assumption in the summary.
    let optimizerBytes = 2 * adapterBytes
    let peakDelta = withTrainer.peak - serving.peak
    let activeAdded = withTrainer.active - activeBeforeAttach
    let gb = 1_000_000_000.0
    let results: [String: JSONNode] = [
        "loaded": .object(["active": .int(loaded.active), "peak": .int(loaded.peak), "cache": .int(loaded.cache)]),
        "serving_only": .object(["active": .int(serving.active), "peak": .int(serving.peak), "cache": .int(serving.cache)]),
        "active_before_attach": .int(activeBeforeAttach),
        "with_trainer": .object(["active": .int(withTrainer.active), "peak": .int(withTrainer.peak), "cache": .int(withTrainer.cache)]),
        "peak_added_bytes": .int(peakDelta),
        "active_added_bytes": .int(activeAdded),
        "adapter_bytes": .int(adapterBytes),
        "optimizer_bytes_assumed": .int(optimizerBytes),
        "optimizer_bytes_assumption": .string("Adam-style first and second moments, 2 x adapter bytes; the Trainer does not expose its optimizer"),
        "optimizer_updates": .int(trainer.optimizerUpdates),
        "micro_steps": .int(trainer.microSteps),
        "timed_out_waiting_for_update": .bool(timedOut),
        "longest_piece_kind_counts": pieceKindCounts(reports),
        "longest_piece_kind_codes": pieceKindCodesNote,
        "gb_definition": .string("1 GB = 1e9 bytes"),
    ]
    // Spec 0001 section 7, A3 (1.0 GB peak is tentative).
    let verdicts = [
        Verdict.atMost("peak_added_gb", value: Double(peakDelta) / gb, threshold: 1.0),
        Verdict.atMost(
            "active_added_bytes", value: Double(activeAdded),
            threshold: Double(adapterBytes + optimizerBytes + 64 * 1_048_576)),
        Verdict.atLeast("optimizer_updates", value: Double(trainer.optimizerUpdates), threshold: 1),
    ]
    return try ctx.finish(results: results, verdicts: verdicts)
}
