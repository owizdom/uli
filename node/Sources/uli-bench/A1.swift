// A1: an adapter trained in the gaps learns the task (design 0002, run a1-learning).

import Foundation
import MLX
import ULIMeasure
import ULINode

struct Graded {
    var correct = 0
    var total = 0
    var failed = 0
    /// Held-out row index, expected label and graded answer of every wrong completion.
    var misses: [(row: Int, label: String, answer: String)] = []
    var accuracy: Double { total == 0 ? 0 : Double(correct) / Double(total) }
}

func missesJSON(_ g: Graded) -> JSONNode {
    .array(g.misses.map { .object(["row": .int($0.row), "label": .string($0.label), "answer": .string($0.answer)]) })
}

/// Grades `rows`. `window` submits that many rows at a time and waits for them before the next
/// window (a1-grade uses 8); nil submits all rows at once, as a1-learning does.
func gradePass(
    ctx: RunContext, scheduler: any ServingScheduler, prompts: A1Prompts, rows: [Row], adapter: AdapterID?,
    idBase: UInt64, window: Int? = nil, promptTokens: (String) throws -> [Int]
) async throws -> Graded {
    var g = Graded()
    let step = max(1, window ?? rows.count)
    var lo = 0
    while lo < rows.count {
        let hi = min(rows.count, lo + step)
        var handles: [(Int, CompletionHandle)] = []
        for i in lo..<hi {
            let req = InferenceRequest(
                id: idBase + UInt64(i), promptTokens: try promptTokens(rows[i].text), maxTokens: prompts.maxNewTokens,
                adapter: adapter, stopTokens: prompts.stopTokens)
            handles.append((i, scheduler.submit(req)))
        }
        for (i, h) in handles {
            let id = idBase + UInt64(i)
            g.total += 1
            do {
                let c = try await h.value()
                recordCompletion(ctx.log, id: id, adapter: adapter, tokens: c.tokens.count, c)
                let answer = prompts.answer(c.tokens)
                if answer == rows[i].label { g.correct += 1 } else { g.misses.append((i, rows[i].label, answer)) }
            } catch {
                recordFailure(ctx.log, id: id, adapter: adapter, error: error)
                g.failed += 1
            }
        }
        lo = hi
    }
    return g
}

func runA1(ctx: RunContext) async throws -> Int32 {
    let data = try Banking77.load(ctx.args.data)
    let base = try await BaseModel.load(directory: ctx.args.model)
    let prompts = A1Prompts(tokenizer: base.tokenizer, labels: data.labels)
    let bank = try AdapterBank(base: base)
    let scheduler = ctx.startScheduler(base: base, bank: bank)
    ctx.sampler.start()

    // 1. Base accuracy with the full label list.
    let baseGrade = try await gradePass(
        ctx: ctx, scheduler: scheduler, prompts: prompts, rows: data.heldout, adapter: nil, idBase: 0,
        promptTokens: prompts.baseTokens)
    print("a1: base accuracy \(baseGrade.accuracy) (\(baseGrade.correct)/\(baseGrade.total))")

    // 2. Train through the scheduler with no serving load.
    let adapter = AdapterID("banking77")
    try bank.create(adapter, config: AdapterConfig(), seed: ctx.args.seed)
    let examples = try prompts.trainingExamples(data.train)
    let trainingConfig = TrainingConfig(
        seed: ctx.args.seed, epochs: ctx.args.epochs, decayEpochs: ctx.args.decayEpochs)
    let trainer = try Trainer(
        base: base, bank: bank, adapter: adapter, examples: examples, config: trainingConfig)
    let trainStart = DispatchTime.now().uptimeNanoseconds
    scheduler.attach(trainer)
    var lastCount = 0
    var lastProgress = DispatchTime.now().uptimeNanoseconds
    while !trainer.isFinished {
        await sleepSeconds(1)
        let n = scheduler.microStepReports.count
        let now = DispatchTime.now().uptimeNanoseconds
        if n != lastCount {
            lastCount = n
            lastProgress = now
        } else if now - lastProgress > 300_000_000_000 {
            // The scheduler drops a trainer whose micro-step throws; no progress for 5 minutes.
            scheduler.detachJob()
            recordMicroSteps(ctx.log, scheduler.microStepReports)
            await scheduler.stop()
            return try ctx.finish(results: [:], verdicts: [], fatal: "training stalled after \(n) micro-steps")
        }
        if n % 50 == 0 && n > 0 { print("a1: \(n) micro-steps, \(trainer.optimizerUpdates) updates") }
    }
    let trainEnd = DispatchTime.now().uptimeNanoseconds
    scheduler.detachJob()
    let reports = scheduler.microStepReports
    recordMicroSteps(ctx.log, reports)

    // 3. Adapter accuracy with the query only.
    let adapterGrade = try await gradePass(
        ctx: ctx, scheduler: scheduler, prompts: prompts, rows: data.heldout, adapter: adapter, idBase: 1_000_000,
        promptTokens: prompts.adapterTokens)
    print("a1: adapter accuracy \(adapterGrade.accuracy) (\(adapterGrade.correct)/\(adapterGrade.total))")
    await scheduler.stop()

    // The trained adapter goes next to the bundle, named after its directory, so the bundle's
    // manifest is unchanged. The scheduler is stopped, so no loop owns the GPU while it is saved.
    var adapterFile: JSONNode = .null
    do {
        let bundle = try ctx.bundleDirectory()
        let file = bundle.lastPathComponent + ".adapter.safetensors"
        try FileManager.default.createDirectory(at: ctx.args.out, withIntermediateDirectories: true)
        let url = ctx.args.out.appendingPathComponent(file)
        try bank.save(adapter, to: url)
        adapterFile = .string(file)
        print("a1: adapter saved to \(url.path)")
    } catch {
        FileHandle.standardError.write(Data("a1: could not save the adapter: \(error)\n".utf8))
    }

    let delta = (adapterGrade.accuracy - baseGrade.accuracy) * 100
    let results: [String: JSONNode] = [
        "base_accuracy": .number(baseGrade.accuracy),
        "base_correct": .int(baseGrade.correct),
        "adapter_accuracy": .number(adapterGrade.accuracy),
        "adapter_correct": .int(adapterGrade.correct),
        "heldout_rows": .int(baseGrade.total),
        "delta_points": .number(delta),
        "failed_requests": .int(baseGrade.failed + adapterGrade.failed),
        "train_rows": .int(examples.count),
        "epochs": .int(ctx.args.epochs),
        "decay_epochs": .int(ctx.args.decayEpochs),
        // The base rate as written ("0.0001"), not the widened Float (9.999999747e-05).
        "learning_rate": .number(Double("\(trainingConfig.learningRate)") ?? Double(trainingConfig.learningRate)),
        "adapter_file": adapterFile,
        "training_wall_seconds": .number(Double(trainEnd - trainStart) / 1e9),
        "micro_steps": .int(trainer.microSteps),
        "optimizer_updates": .int(trainer.optimizerUpdates),
        "final_loss": .opt(reports.last.map { Double($0.loss) }),
        "micro_step_seconds": .stats(Stats(values: reports.map { Double($0.durationNanos) / 1e9 })),
        "prompt_format": prompts.formatSummary(),
        "system": SystemSummary.of(ctx.sampler.currentSamples()).json,
        "base_misses": missesJSON(baseGrade),
        "adapter_misses": missesJSON(adapterGrade),
    ]
    // Spec 0001 section 7, A1 (locked 2026-10-28): adapter accuracy at least base accuracy plus 15 points.
    let verdicts = [
        Verdict.atLeast("a1_delta_points", value: delta, threshold: 15),
        Verdict.atMost("failed_requests", value: Double(baseGrade.failed + adapterGrade.failed), threshold: 0),
    ]
    return try ctx.finish(results: results, verdicts: verdicts)
}
