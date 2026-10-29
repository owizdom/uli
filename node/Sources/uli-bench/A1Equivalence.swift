// a1-equivalence: training through EngineScheduler idle calls computes what the trainer computes
// alone (design 0004 section 8.1, A1e). The first `--steps` micro-steps of A1's training run twice
// from the same initial adapter: by calling Trainer.advance directly, then through idle calls with
// no load. Losses and final adapter arrays are compared bit for bit.

import Foundation
import MLX
import ULIMeasure
import ULINode

/// Every element widened to float32, as its bit pattern.
private func snapshot(_ arrays: [String: MLXArray]) -> [String: ArraySnapshot] {
    var out: [String: ArraySnapshot] = [:]
    for (name, a) in arrays {
        let wide = a.asType(.float32)
        eval(wide)
        out[name] = ArraySnapshot(
            shape: a.shape, dtype: "\(a.dtype)", bits: wide.asArray(Float.self).map { $0.bitPattern })
    }
    return out
}

/// Runs `body` on a thread with the stack the scheduler's training thread has.
private func onTrainingThread<T: Sendable>(_ body: @escaping @Sendable () throws -> T) async throws -> T {
    try await withCheckedThrowingContinuation { (c: CheckedContinuation<T, Error>) in
        let thread = Thread { c.resume(with: Result { try body() }) }
        thread.stackSize = 16 << 20
        thread.start()
    }
}

func runA1Equivalence(ctx: RunContext) async throws -> Int32 {
    let steps = ctx.args.steps
    let data = try Banking77.load(ctx.args.data)
    let base = try await BaseModel.load(directory: ctx.args.model)
    let prompts = A1Prompts(tokenizer: base.tokenizer, labels: data.labels)
    let bank = try AdapterBank(base: base)
    let examples = try prompts.trainingExamples(data.train)
    let config = TrainingConfig(seed: ctx.args.seed, epochs: ctx.args.epochs, decayEpochs: ctx.args.decayEpochs)
    let direct = AdapterID("eq-direct"), idle = AdapterID("eq-idle")
    try bank.create(direct, config: AdapterConfig(), seed: ctx.args.seed)
    try bank.create(idle, config: AdapterConfig(), seed: ctx.args.seed)
    let initialDirect = snapshot(try bank.parameters(of: direct))
    let initialIdle = snapshot(try bank.parameters(of: idle))
    let sameStart = initialDirect == initialIdle
    print("a1-equivalence: initial adapters identical=\(sameStart); \(steps) micro-steps each")

    // Run 1: Trainer.advance called directly, no scheduler.
    let directTrainer = try Trainer(base: base, bank: bank, adapter: direct, examples: examples, config: config)
    let directLosses = try await onTrainingThread {
        var losses: [Float] = []
        while directTrainer.microSteps < steps { losses.append(try directTrainer.microStep().loss) }
        return losses
    }
    let directArrays = snapshot(try bank.parameters(of: direct))
    print("a1-equivalence: direct run done, \(directLosses.count) losses")

    // Run 2: the same trainer code, driven by EngineScheduler idle calls with no request. The gate
    // checks MLX headroom only: this run compares arithmetic, and system memory pressure from other
    // apps would stall the idle calls without touching it.
    let scheduler = try ctx.startServing(base: base, bank: bank, headroomOnlyGate: true)
    ctx.sampler.start()
    let idleTrainer = try Trainer(base: base, bank: bank, adapter: idle, examples: examples, config: config)
    scheduler.attach(idleTrainer)
    var lastCount = 0
    var lastProgress = DispatchTime.now().uptimeNanoseconds
    var stalled = false
    while idleTrainer.microSteps < steps {
        try? await Task.sleep(nanoseconds: 20_000_000)
        let n = idleTrainer.microSteps
        let now = DispatchTime.now().uptimeNanoseconds
        if n != lastCount {
            lastCount = n
            lastProgress = now
        } else if now - lastProgress > 300_000_000_000 {
            stalled = true
            break
        }
    }
    // The next micro-step may have started; dropping it changes neither the adapter nor the counters.
    await scheduler.detachJobAndWait()
    let reports = Array(scheduler.microStepReports.prefix(steps))
    recordMicroSteps(ctx.log, scheduler.microStepReports)
    let overshoot = idleTrainer.microSteps - steps
    await scheduler.stop()
    if stalled { return try ctx.finish(results: [:], verdicts: [], fatal: "idle-call training stalled after \(lastCount) micro-steps") }
    let idleArrays = snapshot(try bank.parameters(of: idle))

    let report = Equivalence.compare(
        lossesA: directLosses, lossesB: reports.map(\.loss), arraysA: directArrays, arraysB: idleArrays)
    print("a1-equivalence: identical=\(report.identical) losses=\(report.stepsCompared) mismatches=\(report.lossMismatches.count) arrays=\(report.arraysCompared) mismatched=\(report.arrayMismatches.count)")
    let results: [String: JSONNode] = [
        "steps_requested": .int(steps),
        "equivalence": report.json,
        "initial_adapters_identical": .bool(sameStart),
        "idle_run_micro_steps_past_requested": .int(overshoot),
        "direct_losses": .array(directLosses.map { .number(Double($0)) }),
        "idle_losses": .array(reports.map { .number(Double($0.loss)) }),
        "train_rows": .int(examples.count),
        "epochs": .int(ctx.args.epochs),
        "decay_epochs": .int(ctx.args.decayEpochs),
        "system": SystemSummary.of(ctx.sampler.currentSamples()).json,
    ]
    // Design 0004 section 11.6, A1e: all losses and every adapter array bit-identical.
    let verdicts = [
        // The bar is the design's 200 micro-steps (design 0004 section 8.1), not `--steps`, so a
        // shorter smoke run cannot report a pass.
        Verdict.atLeast("steps_compared", value: Double(report.stepsCompared), threshold: 200),
        Verdict.atMost("loss_mismatches", value: Double(report.lossMismatches.count + (report.lossCountMismatch ? 1 : 0)), threshold: 0),
        Verdict.atMost("array_mismatches", value: Double(report.arrayMismatches.count), threshold: 0),
        Verdict.atMost("initial_adapter_mismatch", value: sameStart ? 0 : 1, threshold: 0),
        Verdict.atMost("idle_run_micro_steps_past_requested", value: Double(overshoot), threshold: 0),
    ]
    return try ctx.finish(results: results, verdicts: verdicts)
}
