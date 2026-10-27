// A2: training does not hurt serving beyond one micro-step (design 0002, run a2-serving).

import Foundation
import MLX
import ULIMeasure
import ULINode

private struct ArmResult {
    var index: Int
    var candidate: Bool
    var startNanos: UInt64
    var endNanos: UInt64
    var failed = 0
    var requests = 0
    var ttft: [Double] = []
    var addedWait: [Double] = []
    var microStepSeconds: [Double] = []
    var optimizerUpdates = 0
    var updatesPerMinute: Double = 0
}

/// Added wait of each request: the time between the moment it could have started and its first
/// token during which a micro-step was running. The moment it could have started is the later of
/// its enqueue time and the previous request's finish (the scheduler serves one request at a time).
private func addedWaits(_ done: [Completion], _ steps: [MicroStepReport]) -> [Double] {
    let ordered = done.sorted { $0.enqueuedNanos < $1.enqueuedNanos }
    var prevFinish: UInt64 = 0
    var out: [Double] = []
    for c in ordered {
        let couldStart = max(c.enqueuedNanos, prevFinish)
        var overlap: UInt64 = 0
        for s in steps {
            let lo = max(s.startNanos, couldStart)
            let hi = min(s.endNanos, c.firstTokenNanos)
            if hi > lo { overlap += hi - lo }
        }
        out.append(Double(overlap) / 1e9)
        prevFinish = max(prevFinish, c.finishedNanos)
    }
    return out
}

func runA2(ctx: RunContext) async throws -> Int32 {
    let data = try Banking77.load(ctx.args.data)
    let base = try await BaseModel.load(directory: ctx.args.model)
    let prompts = A1Prompts(tokenizer: base.tokenizer, labels: data.labels)
    let bank = try AdapterBank(base: base)
    let scheduler = Scheduler(base: base, bank: bank)
    scheduler.start()
    ctx.sampler.start()

    let armSeconds = ctx.args.minutes * 60
    let promptCount = 512
    let loadPrompts = try fixedLengthPrompts(
        tokenizer: base.tokenizer, rows: data.train, count: promptCount, tokens: 200, seed: ctx.args.seed)
    let examples = try prompts.trainingExamples(data.train)

    // Two warm-up requests outside the bundle's request events, so kernels are compiled.
    for i in 0..<2 {
        _ = try await scheduler.submit(
            InferenceRequest(id: UInt64.max - UInt64(i), promptTokens: loadPrompts[i], maxTokens: 64)).value()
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
            try bank.create(id, config: AdapterConfig(), seed: ctx.args.seed)
            // Epochs large enough that the job outlasts the arm.
            trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: examples,
                config: TrainingConfig(seed: ctx.args.seed, epochs: 1000))
            adapter = id
        }
        let armStart = DispatchTime.now().uptimeNanoseconds
        ctx.log.append("arm_start", values: ["arm": Double(index), "candidate": candidate ? 1 : 0], at: armStart)
        if let trainer { scheduler.attach(trainer) }

        let t0 = ContinuousClock.now
        var handles: [(UInt64, CompletionHandle)] = []
        for (i, offset) in arrivals.enumerated() {
            let due = t0 + .nanoseconds(Int64(offset * 1e9))
            try? await Task.sleep(until: due, clock: .continuous)
            let id = UInt64(index) * 100_000 + UInt64(i)
            let req = InferenceRequest(
                id: id, promptTokens: loadPrompts[(i + Int(pair) * 7) % promptCount], maxTokens: 64)
            handles.append((id, scheduler.submit(req)))
        }
        // Wait out the rest of the arm, then drain the queue.
        let remaining = armSeconds - Double((ContinuousClock.now - t0).components.seconds)
        await sleepSeconds(remaining)
        let windowEnd = DispatchTime.now().uptimeNanoseconds

        var result = ArmResult(index: index, candidate: candidate, startNanos: armStart, endNanos: windowEnd)
        var completions: [Completion] = []
        for (id, h) in handles {
            result.requests += 1
            do {
                let c = try await h.value()
                recordCompletion(ctx.log, id: id, adapter: nil, tokens: c.tokens.count, c)
                // A request that did not produce all 64 tokens counts as failed.
                if c.tokens.count != 64 { result.failed += 1 }
                completions.append(c)
                result.ttft.append(Double(c.firstTokenNanos - c.enqueuedNanos) / 1e9)
            } catch {
                recordFailure(ctx.log, id: id, adapter: nil, error: error)
                result.failed += 1
            }
        }
        // The next arm must not start while this arm's last micro-step is still running.
        await scheduler.detachJobAndWait()
        ctx.log.append("arm_end", values: ["arm": Double(index), "candidate": candidate ? 1 : 0])
        if candidate, let adapter {
            let steps = scheduler.microStepReports.filter { $0.endNanos > armStart && $0.startNanos < windowEnd }
            result.microStepSeconds = steps.map { Double($0.durationNanos) / 1e9 }
            result.optimizerUpdates = steps.filter { $0.optimizerUpdated && $0.endNanos <= windowEnd }.count
            result.updatesPerMinute = Double(result.optimizerUpdates) / ctx.args.minutes
            result.addedWait = addedWaits(completions, steps)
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
    let stepStats = Stats(values: cand.flatMap(\.microStepSeconds))
    let failed = arms.reduce(0) { $0 + $1.failed }
    let minUpdates = cand.map(\.updatesPerMinute).min()

    func armJSON(_ a: ArmResult) -> JSONNode {
        .object([
            "arm": .int(a.index), "candidate": .bool(a.candidate), "requests": .int(a.requests),
            "failed_requests": .int(a.failed),
            "ttft_seconds": .stats(Stats(values: a.ttft)),
            "added_wait_seconds": .stats(Stats(values: a.addedWait)),
            "micro_step_seconds": .stats(Stats(values: a.microStepSeconds)),
            "optimizer_updates": .int(a.optimizerUpdates),
            "optimizer_updates_per_minute": .number(a.updatesPerMinute),
        ])
    }
    let results: [String: JSONNode] = [
        "minutes_per_arm": .number(ctx.args.minutes),
        "rate_per_second": .number(ctx.args.rate), "prompt_tokens": .int(200), "output_tokens": .int(64),
        "arms": .array(arms.map(armJSON)),
        "baseline_ttft_seconds": .stats(baseTTFT),
        "candidate_ttft_seconds": .stats(candTTFT),
        "candidate_micro_step_seconds": .stats(stepStats),
        "candidate_added_wait_seconds": .stats(Stats(values: cand.flatMap(\.addedWait))),
        "added_wait_definition": .string(
            "per request, seconds between the moment it could have started (later of its enqueue time and the previous request's finish) and its first token during which a micro-step was running"),
        "arm_pairing": .string("arms 0,1 share one arrival schedule and prompts; arms 2,3 share another"),
        "failed_requests": .int(failed),
    ]
    // Spec 0001 section 7, A2. The micro-step p99 threshold (1.0 s) is tentative.
    // Full-length runs only: with fewer minutes the thresholds are still computed but the run
    // is not the one the spec defines, so it carries `smoke: true`.
    let p50 = candTTFT.p50, bp50 = baseTTFT.p50
    let verdicts = [
        Verdict.atMost("failed_requests", value: Double(failed), threshold: 0),
        Verdict.atMost("ttft_p50_seconds", value: p50, threshold: (bp50 ?? .nan) * 1.10),
        Verdict.atMost(
            "ttft_p99_seconds", value: candTTFT.p99,
            threshold: (baseTTFT.p99 ?? .nan) + (stepStats.p99 ?? .nan) + 0.100),
        Verdict.atMost("micro_step_p99_seconds", value: stepStats.p99, threshold: 1.0),
        Verdict.atLeast("optimizer_updates_per_minute_min_arm", value: minUpdates, threshold: 1.0),
    ]
    var out = results
    out["smoke"] = .bool(ctx.args.minutes < 10)
    return try ctx.finish(results: out, verdicts: verdicts)
}
