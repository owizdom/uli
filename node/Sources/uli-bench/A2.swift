// A2: training does not hurt serving beyond one piece (design 0002 run a2-serving; design 0003).

import Foundation
import MLX
import ULIMeasure
import ULINode

private struct ArmResult {
    var index: Int
    var candidate: Bool
    var startNanos: UInt64
    var endNanos: UInt64
    /// When the arm's drain and its last micro-step finished; the system summary covers up to here.
    var drainEndNanos: UInt64 = 0
    var failed = 0
    var requests = 0
    var ttft: [Double] = []
    /// TTFT by request index within the arm's schedule, for pairing with the partner arm.
    var ttftByIndex: [Int: Double] = [:]
    /// Per micro-step: longest piece, compute time, and wall span including suspended time.
    var pieceSeconds: [Double] = []
    var computeSeconds: [Double] = []
    var spanSeconds: [Double] = []
    var reports: [MicroStepReport] = []
    var optimizerUpdates = 0
    var updatesPerMinute: Double = 0
    /// Request lifetimes (enqueued, finished) of the completed requests, for the idle fraction.
    var intervals: [(start: UInt64, end: UInt64)] = []
    var engine: EngineArmSummary?
}

/// Trains a throwaway adapter through idle calls, with no request in flight, until one optimizer
/// update completes or `TrainingWarmup.timeoutSeconds` pass, then detaches the trainer and removes
/// the adapter. The micro-steps fall before arm 0, outside every arm window.
private func runTrainingWarmup(
    ctx: RunContext, scheduler: any ServingScheduler, bank: AdapterBank, base: BaseModel,
    examples: [TrainingExample], adapterConfig: AdapterConfig, trainingConfig: TrainingConfig
) async throws -> TrainingWarmup {
    let id = AdapterID("a2-warmup")
    try bank.create(id, config: adapterConfig, seed: ctx.args.seed)
    let trainer = try Trainer(base: base, bank: bank, adapter: id, examples: examples, config: trainingConfig)
    let reportsBefore = scheduler.microStepReports.count
    let t0 = ContinuousClock.now
    let attachNanos = DispatchTime.now().uptimeNanoseconds
    scheduler.attach(trainer)
    while ContinuousClock.now - t0 < .seconds(TrainingWarmup.timeoutSeconds),
        !scheduler.microStepReports.dropFirst(reportsBefore).contains(where: \.optimizerUpdated)
    {
        await sleepSeconds(0.25)
    }
    await scheduler.detachJobAndWait()
    let elapsed = ContinuousClock.now - t0
    let steps = scheduler.microStepReports.dropFirst(reportsBefore).map { r in
        // Two sublayers per layer (Qwen3.5), as for the arms' `piece` events.
        let kinds = Trainer.pieceInfos(pieces: r.pieces, sublayers: 2).map(\.kind)
        let update = zip(kinds, r.pieceNanos).filter { $0.0 == "update" }.map(\.1).max() ?? 0
        return TrainingWarmup.Step(
            optimizerUpdated: r.optimizerUpdated, longestPieceNanos: r.longestPieceNanos,
            longestPieceKind: r.longestPieceKind, updatePieceNanos: update,
            endSeconds: Double(r.endNanos &- attachNanos) / 1e9)
    }
    try bank.setActive(nil)
    try bank.remove(id)
    return TrainingWarmup(
        steps: steps, seconds: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) / 1e18)
}

func runA2(ctx: RunContext) async throws -> Int32 {
    let data = try Banking77.load(ctx.args.data)
    let base = try await BaseModel.load(directory: ctx.args.model)
    let prompts = A1Prompts(tokenizer: base.tokenizer, labels: data.labels)
    let bank = try AdapterBank(base: base)
    let scheduler = try ctx.startServing(base: base, bank: bank)
    ctx.sampler.start()

    let armSeconds = ctx.args.minutes * 60
    let promptCount = 512
    let loadPrompts = try fixedLengthPrompts(
        tokenizer: base.tokenizer, rows: data.train, count: promptCount, tokens: 200, seed: ctx.args.seed)
    let examples = try prompts.trainingExamples(data.train)
    let adapterConfig = AdapterConfig()
    // Epochs large enough that the job outlasts the arm.
    let trainingConfig = TrainingConfig(seed: ctx.args.seed, epochs: 1000)

    // Two warm-up requests outside the bundle's request events, so kernels are compiled.
    for i in 0..<2 {
        _ = try await scheduler.submit(
            InferenceRequest(id: UInt64.max - UInt64(i), promptTokens: loadPrompts[i], maxTokens: 64)).value()
    }

    // On EngineV2 the first training in a process also pays one-time costs, so a throwaway
    // trainer runs one optimizer update before arm 0 (design 0004 section 10.6).
    var trainingWarmup: TrainingWarmup?
    if ctx.args.engine == "v2" {
        let warmup = try await runTrainingWarmup(
            ctx: ctx, scheduler: scheduler, bank: bank, base: base, examples: examples,
            adapterConfig: adapterConfig, trainingConfig: trainingConfig)
        print(
            "a2: training warm-up micro_steps=\(warmup.microSteps) updates=\(warmup.optimizerUpdates) "
                + "seconds=\(warmup.seconds)")
        if let reason = warmup.invalidReason {
            recordMicroSteps(ctx.log, scheduler.microStepReports)
            await scheduler.stop()
            return try ctx.finish(results: ["training_warmup": warmup.json], verdicts: [], fatal: reason)
        }
        trainingWarmup = warmup
    }

    // Arms alternate baseline, candidate, baseline, candidate. A pair shares one arrival
    // schedule (seed + pair index) and one prompt order, so the two arms see the same load.
    var arms: [ArmResult] = []
    for index in 0..<4 {
        let candidate = index % 2 == 1
        let pair = UInt64(index / 2)
        let arrivals = PoissonSchedule.arrivals(
            ratePerSecond: ctx.args.rate, durationSeconds: armSeconds, seed: ctx.args.seed &+ pair)
        var trainer: Trainer?
        var adapter: AdapterID?
        if candidate {
            let id = AdapterID("a2-arm\(index)")
            try bank.create(id, config: adapterConfig, seed: ctx.args.seed)
            trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: examples, config: trainingConfig)
            adapter = id
        }
        let countersAtStart = ctx.engineCounters()
        let armStart = DispatchTime.now().uptimeNanoseconds
        ctx.log.append("arm_start", values: ["arm": Double(index), "candidate": candidate ? 1 : 0], at: armStart)
        if let trainer { scheduler.attach(trainer) }

        let t0 = ContinuousClock.now
        var handles: [(Int, UInt64, CompletionHandle)] = []
        for (i, offset) in arrivals.enumerated() {
            let due = t0 + .nanoseconds(Int64(offset * 1e9))
            try? await Task.sleep(until: due, clock: .continuous)
            let id = UInt64(index) * 100_000 + UInt64(i)
            let req = InferenceRequest(
                id: id, promptTokens: loadPrompts[(i + Int(pair) * 7) % promptCount], maxTokens: 64)
            handles.append((i, id, scheduler.submit(req)))
        }
        // Wait out the rest of the arm, then drain the queue.
        let remaining = armSeconds - Double((ContinuousClock.now - t0).components.seconds)
        await sleepSeconds(remaining)
        let windowEnd = DispatchTime.now().uptimeNanoseconds

        var result = ArmResult(index: index, candidate: candidate, startNanos: armStart, endNanos: windowEnd)
        for (i, id, h) in handles {
            result.requests += 1
            do {
                let c = try await h.value()
                recordCompletion(ctx.log, id: id, adapter: nil, tokens: c.tokens.count, c)
                // A request that did not produce all 64 tokens counts as failed.
                if c.tokens.count != 64 { result.failed += 1 }
                result.intervals.append((c.enqueuedNanos, c.finishedNanos))
                let ttft = Double(c.firstTokenNanos - c.enqueuedNanos) / 1e9
                result.ttft.append(ttft)
                result.ttftByIndex[i] = ttft
            } catch {
                recordFailure(ctx.log, id: id, adapter: nil, error: error)
                result.failed += 1
            }
        }
        // The next arm must not start while this arm's last micro-step is still running.
        await scheduler.detachJobAndWait()
        result.drainEndNanos = DispatchTime.now().uptimeNanoseconds
        if let a = countersAtStart, let b = ctx.engineCounters() {
            let idle = IdleFraction.compute(intervals: result.intervals, windowStart: armStart, windowEnd: windowEnd)
            result.engine = EngineArmSummary.between(start: a, end: b, idleFraction: idle)
        }
        ctx.log.append("arm_end", values: ["arm": Double(index), "candidate": candidate ? 1 : 0])
        if candidate, let adapter {
            let steps = scheduler.microStepReports.filter { $0.endNanos > armStart && $0.startNanos < windowEnd }
            result.reports = steps
            do {
                // One `piece` event per piece (design 0003, amendment 14). id is the micro-step's
                // index in the scheduler's reports.
                let all = scheduler.microStepReports
                // The bench target does not link MLXLLM: labels come from the piece count,
                // with two sublayers per layer (Qwen3.5).
                for r in steps {
                    let labels = Trainer.pieceInfos(pieces: r.pieces, sublayers: 2)
                    let step = UInt64(all.firstIndex(where: { $0.startNanos == r.startNanos }) ?? 0)
                    for (n, ns) in r.pieceNanos.enumerated() {
                        let info = labels[n]
                        ctx.log.append(
                            "piece", id: step,
                            values: [
                                "index": Double(n), "kind": Double(pieceKindCode(info.kind)),
                                "layer": Double(info.layer ?? -1), "part": Double(info.part ?? -1),
                                "ns": Double(ns),
                            ], at: r.endNanos)
                    }
                }
            }
            result.pieceSeconds = steps.map { Double($0.longestPieceNanos) / 1e9 }
            result.computeSeconds = steps.map { Double($0.computeNanos) / 1e9 }
            result.spanSeconds = steps.map { Double($0.durationNanos) / 1e9 }
            result.optimizerUpdates = steps.filter { $0.optimizerUpdated && $0.endNanos <= windowEnd }.count
            result.updatesPerMinute = Double(result.optimizerUpdates) / ctx.args.minutes
            try bank.setActive(nil)
            try bank.remove(adapter)
        }
        arms.append(result)
        print("a2: arm \(index) candidate=\(candidate) requests=\(result.requests) failed=\(result.failed)")
    }
    recordMicroSteps(ctx.log, scheduler.microStepReports)
    await scheduler.stop()

    let baseline = arms.filter { !$0.candidate }
    let cand = arms.filter { $0.candidate }
    let baseTTFT = Stats(values: baseline.flatMap(\.ttft))
    let candTTFT = Stats(values: cand.flatMap(\.ttft))
    let pieceStats = Stats(values: cand.flatMap(\.pieceSeconds))
    // Arms 0 and 1, and arms 2 and 3, replay one schedule: pair their requests by index.
    let addedWait = stride(from: 0, to: arms.count - 1, by: 2).flatMap {
        pairedDifferences(baseline: arms[$0].ttftByIndex, candidate: arms[$0 + 1].ttftByIndex)
    }
    let failed = arms.reduce(0) { $0 + $1.failed }
    let minUpdates = cand.map(\.updatesPerMinute).min()

    // Sample times are seconds since the sampler started; arm bounds are uptime nanoseconds.
    let allSamples = ctx.sampler.currentSamples()
    let samplerStart = ctx.sampler.startUptimeNanos
    func armSystem(_ a: ArmResult) -> JSONNode {
        let lo = Double(Int64(a.startNanos) - Int64(samplerStart)) / 1e9
        let hi = Double(Int64(a.drainEndNanos) - Int64(samplerStart)) / 1e9
        return SystemSummary.window(allSamples, from: lo, to: hi).json
    }

    func armJSON(_ a: ArmResult) -> JSONNode {
        var fields: [String: JSONNode] = [
            "system": armSystem(a),
            "arm": .int(a.index), "candidate": .bool(a.candidate), "requests": .int(a.requests),
            "failed_requests": .int(a.failed),
            "ttft_seconds": .stats(Stats(values: a.ttft)),
            "longest_piece_seconds": .stats(Stats(values: a.pieceSeconds)),
            "micro_step_compute_seconds": .stats(Stats(values: a.computeSeconds)),
            "micro_step_span_seconds": .stats(Stats(values: a.spanSeconds)),
            "optimizer_updates": .int(a.optimizerUpdates),
            "optimizer_updates_per_minute": .number(a.updatesPerMinute),
        ]
        if let e = a.engine { fields["engine"] = e.json }
        return .object(fields)
    }
    let results: [String: JSONNode] = [
        "minutes_per_arm": .number(ctx.args.minutes),
        "rate_per_second": .number(ctx.args.rate), "prompt_tokens": .int(200), "output_tokens": .int(64),
        "arms": .array(arms.map(armJSON)),
        "baseline_ttft_seconds": .stats(baseTTFT),
        "candidate_ttft_seconds": .stats(candTTFT),
        "candidate_longest_piece_seconds": .stats(pieceStats),
        "candidate_micro_step_compute_seconds": .stats(Stats(values: cand.flatMap(\.computeSeconds))),
        "added_wait_seconds": .stats(Stats(values: addedWait)),
        "added_wait_definition": .string(
            "per request index, candidate-arm TTFT minus the TTFT of the same index in the paired baseline arm, which replays the same arrival schedule and prompts"),
        "arm_pairing": .string("arms 0,1 share one arrival schedule and prompts; arms 2,3 share another"),
        "failed_requests": .int(failed),
        "longest_piece_kind_counts": pieceKindCounts(cand.flatMap(\.reports)),
        "longest_piece_kind_codes": pieceKindCodesNote,
    ]
    // Spec 0001 section 7, A2, as amended 2026-10-27: a request waits behind one piece.
    // Full-length runs only: with fewer minutes the thresholds are still computed but the run
    // is not the one the spec defines, so it carries `smoke: true`.
    let p50 = candTTFT.p50, bp50 = baseTTFT.p50
    let verdicts = [
        Verdict.atMost("failed_requests", value: Double(failed), threshold: 0),
        Verdict.atMost("ttft_p50_seconds", value: p50, limit: bp50.map { $0 * 1.10 }),
        Verdict.atMost(
            "ttft_p99_seconds", value: candTTFT.p99,
            limit: baseTTFT.p99.flatMap { b in pieceStats.p99.map { b + $0 + 0.100 } }),
        Verdict.atMost("longest_piece_p99_seconds", value: pieceStats.p99, threshold: 0.25),
        Verdict.atLeast("optimizer_updates_per_minute_min_arm", value: minUpdates, threshold: 1.0),
    ]
    var out = results
    out["smoke"] = .bool(ctx.args.minutes < 10)
    if let trainingWarmup { out["training_warmup"] = trainingWarmup.json }
    return try ctx.finish(results: out, verdicts: verdicts)
}
