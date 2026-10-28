// Design 0003: layer-granular stepping through Trainer.advance(shouldYield:).
//
// A tiny model has 4 decoder layers of 2 sublayers each, so one micro-step is
// 2 * 4 * 2 + 3 = 19 pieces: embed, 8 forward pieces, head, 8 backward pieces, update
// (design 0003, amendment 13).

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("Advance")
    struct AdvanceTests {
        static let rank4 = AdapterConfig(rank: 4)
        static let layers = 4
        static let sublayers = 2
        static let piecesPerMicroStep = 2 * layers * sublayers + 3

        // MARK: Helpers

        /// A fresh adapter with `a` from `seed` and a non-zero random `b`, so that every
        /// adapter array receives a non-zero gradient (with `b = 0` the gradient of `a` is 0).
        static func makeAdapter(_ bank: AdapterBank, _ id: AdapterID, seed: UInt64) throws {
            try bank.create(id, config: rank4, seed: seed)
            var arrays = try bank.arrays(of: id)
            let keys = arrays.keys.filter { $0.hasSuffix(".lora_b") }.sorted()
            let splits = MLXRandom.split(key: MLXRandom.key(seed &+ 1000), into: max(keys.count, 1))
            for (key, split) in zip(keys, splits) {
                arrays[key] = MLXRandom.normal(arrays[key]!.shape, key: split) * 0.05
            }
            eval(Array(arrays.values))
            try bank.replace(id, arrays: arrays)
        }

        static let longExamples: [TrainingExample] = (0 ..< 24).map {
            TrainingExample(
                prompt: "The quick brown fox number \($0) jumps over the lazy dog and then",
                completion: " rests under tree \($0 * 3)")
        }

        static func layerCount(_ base: BaseModel) throws -> Int {
            try #require(base.model as? LayerwiseLanguageModel).layerwiseCount
        }

        // MARK: Invariant 2

        @Test("invariant2_piecewiseUpdateEqualsWholeStepReferenceUpdate")
        func piecewiseGradientsEqualWholeStep() throws {
            let learningRate: Float = 1e-3
            let example = TrainingExample(
                prompt: "the quick brown fox", completion: " jumps over")
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try Self.makeAdapter(bank, id, seed: 21)
            let initial = Tiny.snapshot(try bank.arrays(of: id))

            // Reference: full forward, one valueAndGrad, one AdamW step, public MLX API only.
            let prompt = base.tokenizer.encode(text: example.prompt)
            let tokens = prompt + base.tokenizer.encode(text: example.completion)
            let targets = MLXArray(Array(tokens.dropFirst()))
            let mask = MLXArray((1 ..< tokens.count).map { $0 >= prompt.count ? Float(1) : 0 })
            let count = max(mask.sum().item(Float.self), 1)
            let input = MLXArray(Array(tokens.dropLast()))[.newAxis]
            let names = initial.keys.sorted()
            let model = base.model
            Tiny.module(base).train(true)
            let (values, gradients) = valueAndGrad(
                { (params: [MLXArray]) -> [MLXArray] in
                    let bound = Dictionary(uniqueKeysWithValues: zip(names, params))
                    let logits = bank.withBound(id, arrays: bound) { model(input, cache: nil) }
                    let ce = crossEntropy(
                        logits: logits[0].asType(.float32), targets: targets, reduction: .none)
                    return [(ce * mask).sum() / count]
                },
                argumentNumbers: Array(0 ..< names.count))(names.map { initial[$0]! })
            Tiny.module(base).train(false)
            eval(values + gradients)
            let optimizer = AdamW(learningRate: learningRate, biasCorrection: true)
            var expected: [String: MLXArray] = [:]
            for (name, gradient) in zip(names, gradients) {
                let p = initial[name]!
                expected[name] = optimizer.applySingle(
                    gradient: gradient, parameter: p, state: optimizer.newState(parameter: p)).0
            }
            eval(Array(expected.values))
            let moved = expected.contains { Tiny.maxAbsDiff($0.value, initial[$0.key]!) > 0 }
            try #require(moved, "the reference update did not move any array; the test would be vacuous")

            // Under test: the same single example through advance, accumulation 1.
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: [example],
                config: TrainingConfig(
                    maxTokens: 64, accumulation: 1, learningRate: learningRate, seed: 0, epochs: 1))
            let report = try #require(try trainer.advance(shouldYield: { false }))
            #expect(report.optimizerUpdated)
            #expect(abs(report.loss - values[0].item(Float.self)) <= 1e-5 * max(1, abs(report.loss)))

            // Tolerance: an AdamW first step moves every element by about learningRate (1e-3).
            // A wrong gradient sign moves an element 2e-3 away from the reference, 100 times the
            // 2e-5 allowed here, while float reordering between a recomputed layer and the
            // full forward (about 1e-6 relative) cannot flip a sign except on gradients that are
            // already zero within rounding.
            let after = try bank.arrays(of: id)
            #expect(Set(after.keys) == Set(expected.keys))
            for (name, want) in expected {
                let diff = Tiny.maxAbsDiff(after[name]!, want)
                #expect(diff <= 2e-5, "\(name) differs from the whole-step reference by \(diff)")
            }
        }

        // MARK: Invariant 2, raw gradients (review R2-2)

        @Test("invariant2_piecewiseRawGradientsEqualWholeSequenceReferenceGradients")
        func piecewiseRawGradientsEqualReference() throws {
            let example = TrainingExample(prompt: "the quick brown fox", completion: " jumps over")
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try Self.makeAdapter(bank, id, seed: 21)
            let initial = Tiny.snapshot(try bank.arrays(of: id))

            let prompt = base.tokenizer.encode(text: example.prompt)
            let tokens = prompt + base.tokenizer.encode(text: example.completion)
            let targets = MLXArray(Array(tokens.dropFirst()))
            let mask = MLXArray((1 ..< tokens.count).map { $0 >= prompt.count ? Float(1) : 0 })
            let count = max(mask.sum().item(Float.self), 1)
            let input = MLXArray(Array(tokens.dropLast()))[.newAxis]
            let names = initial.keys.sorted()
            let model = base.model
            Tiny.module(base).train(true)
            let (values, gradients) = valueAndGrad(
                { (params: [MLXArray]) -> [MLXArray] in
                    let bound = Dictionary(uniqueKeysWithValues: zip(names, params))
                    let logits = bank.withBound(id, arrays: bound) { model(input, cache: nil) }
                    let ce = crossEntropy(
                        logits: logits[0].asType(.float32), targets: targets, reduction: .none)
                    return [(ce * mask).sum() / count]
                },
                argumentNumbers: Array(0 ..< names.count))(names.map { initial[$0]! })
            Tiny.module(base).train(false)
            eval(values + gradients)

            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: [example],
                config: TrainingConfig(
                    maxTokens: 64, accumulation: 1, learningRate: 1e-3, seed: 0, epochs: 1))
            #expect(trainer.lastStepGradients.isEmpty, "gradients exist before any micro-step")
            _ = try #require(try trainer.advance(shouldYield: { false }))
            let got = trainer.lastStepGradients
            #expect(Set(got.keys) == Set(names))

            // Tolerance: both sides are float32 and differ at most by reordering of the same
            // products (a recomputed layer against the full forward). Measured on this tiny
            // model the 38 arrays agree exactly (difference 0), so 1e-3 of each array's largest
            // gradient is slack for other GPUs, and still far below a wrong layer: doubling one
            // layer's gradient moves its arrays by 100% of their scale and fails (checked by a
            // scratch edit, 8 arrays failed). The 1e-8 floor only matters for all-zero arrays.
            var nonzero = 0
            for (name, want) in zip(names, gradients) {
                let g = try #require(got[name], "no gradient for \(name)")
                #expect(g.shape == want.shape && g.dtype == want.dtype)
                let scale = abs(want.asType(.float32)).max().item(Float.self)
                if scale > 0 { nonzero += 1 }
                let diff = Tiny.maxAbsDiff(g, want)
                #expect(
                    allClose(g.asType(.float32), want.asType(.float32), rtol: 1e-3, atol: Double(1e-3 * scale + 1e-8))
                        .item(Bool.self),
                    "\(name): max difference \(diff), scale \(scale)")
            }
            #expect(nonzero == names.count, "only \(nonzero) of \(names.count) reference gradients are non-zero")
        }

        // MARK: The update is the last piece (design 0003, amendment 8)

        @Test("amendment8_updateIsALastPieceWithAYieldPointBeforeIt")
        func updatePieceHasAYieldPointBeforeIt() throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try Self.makeAdapter(bank, id, seed: 13)
            let before = Tiny.snapshot(try bank.arrays(of: id))
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Tiny.examples(3),
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 1, learningRate: 0.02, seed: 5, epochs: 1))

            // Yield at the boundary before the update piece: the ask that follows the 18th piece.
            var asks = 0
            let first = try trainer.advance(shouldYield: {
                asks += 1
                return asks == Self.piecesPerMicroStep - 1
            })
            #expect(first == nil, "no yield point before the update piece")
            #expect(asks == Self.piecesPerMicroStep - 1)
            #expect(trainer.isSuspended)
            #expect(trainer.microSteps == 0 && trainer.optimizerUpdates == 0, "the update ran before the yield point")
            let now = try bank.arrays(of: id)
            for (key, was) in before {
                #expect(Tiny.same(was, now[key]!), "\(key) changed before the update piece")
            }

            // The update is exactly one piece: the next call runs it without asking again.
            var askedAfter = 0
            let report = try #require(try trainer.advance(shouldYield: { askedAfter += 1; return true }))
            #expect(askedAfter == 0, "the update piece was split or followed by a yield point")
            #expect(report.pieces == Self.piecesPerMicroStep)
            #expect(report.optimizerUpdated)
            #expect(trainer.microSteps == 1 && !trainer.isSuspended)
        }

        // MARK: Diagnostics (design 0003, amendment 9)

        @Test("amendment9_longestPieceKindIsOneOfFiveAndUpdateOccurs")
        func longestPieceKindValues() throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try Self.makeAdapter(bank, id, seed: 13)
            // Accumulation 1 makes every micro-step end with an AdamW update.
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Tiny.examples(40),
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 1, learningRate: 0.02, seed: 5, epochs: 1))
            let allowed: Set<String> = ["embed", "forward", "head", "backward", "update"]
            var seen: [String: Int] = [:]
            for _ in 0 ..< 40 {
                let r = try trainer.microStep()
                #expect(allowed.contains(r.longestPieceKind), "kind '\(r.longestPieceKind)'")
                seen[r.longestPieceKind, default: 0] += 1
            }
            #expect(seen["update", default: 0] > 0, "the update was never the longest piece in 40 micro-steps: \(seen)")
        }

        @Test("amendment9_defaultReportKindIsEmptyAndShortSequenceUpdateIsAnUpdatePiece")
        func shortSequenceKind() throws {
            #expect(MicroStepReport(loss: 0, tokens: 0, optimizerUpdated: false, durationNanos: 1).longestPieceKind == "")
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try Self.makeAdapter(bank, id, seed: 13)
            // One byte of prompt, nothing else: a sequence under 2 tokens is one update piece.
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id,
                examples: [TrainingExample(prompt: "a", completion: "")],
                config: TrainingConfig(maxTokens: 64, accumulation: 1, epochs: 1))
            let r = try trainer.microStep()
            #expect(r.pieces == 1)
            #expect(r.longestPieceKind == "update")
        }

        // MARK: Invariant 1

        @Test("invariant1_requestStartsAfterAtMostOnePieceAndEveryReportHasAllPieces")
        func requestStartsAfterAtMostOnePiece() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let count = try Self.layerCount(base)
            try Self.makeAdapter(bank, AdapterID("job"), seed: 3)
            let trainer = try Trainer(
                base: base, bank: bank, adapter: AdapterID("job"), examples: Self.longExamples,
                config: TrainingConfig(
                    maxTokens: 128, accumulation: 2, learningRate: 0.01, seed: 9, epochs: 100))

            func request(_ i: Int) -> InferenceRequest {
                InferenceRequest(id: UInt64(i), promptTokens: Tiny.prompt(i), maxTokens: 3)
            }

            // Idle latency of the same request shape: prefill plus the first token.
            let baseline: UInt64 = try await Tiny.withScheduler(base: base, bank: bank) { s in
                var worst: UInt64 = 0
                for i in 0 ..< 4 {
                    let done = try await Tiny.run(s, request(i))
                    if i > 0 { worst = max(worst, done.firstTokenNanos - done.enqueuedNanos) }
                }
                return worst
            }

            let (completions, reports) = try await Tiny.withScheduler(base: base, bank: bank) {
                s -> ([Completion], [MicroStepReport]) in
                s.attach(trainer)
                let warm = await Tiny.waitUntil(timeout: 20) { s.microStepReports.count >= 2 }
                try #require(warm, "the job never trained in the gaps")
                var out: [Completion] = []
                for round in 0 ..< 40 {
                    // Deterministic jitter of 0 to 28 ms so submissions land at varied
                    // points of a micro-step.
                    try await Task.sleep(nanoseconds: UInt64(round * 7919 % 29) * 1_000_000)
                    out.append(try await Tiny.run(s, request(round)))
                }
                await s.detachJobAndWait()
                return (out, s.microStepReports)
            }

            for (i, r) in reports.enumerated() {
                #expect(r.pieces == 2 * count * Self.sublayers + 3, "report \(i): \(r.pieces) pieces")
                #expect(r.longestPieceNanos > 0, "report \(i) has no longest piece")
                #expect(r.longestPieceNanos <= r.durationNanos, "report \(i): piece longer than step")
            }

            // Slack: serving the request takes about the idle latency (counted twice), and the
            // loop thread needs a wake-up between the piece and the request; 20 ms covers both.
            // A whole-micro-step wait, tens of ms on this model, breaks the first expectation.
            let slack: UInt64 = 20_000_000
            var checked = 0
            for done in completions {
                guard
                    let r = reports.first(where: {
                        $0.startNanos < done.enqueuedNanos
                            && done.enqueuedNanos
                                <= $0.endNanos - $0.longestPieceNanos - 2 * baseline - slack
                    })
                else { continue }
                checked += 1
                let wait = done.firstTokenNanos - done.enqueuedNanos
                #expect(
                    done.firstTokenNanos < r.endNanos,
                    "the first token came after the micro-step that was running at submission ended")
                #expect(
                    wait <= r.longestPieceNanos + 2 * baseline + slack,
                    "waited \(wait) ns, longest piece \(r.longestPieceNanos) ns, idle \(baseline) ns")
            }
            #expect(
                checked >= 3,
                "only \(checked) of \(completions.count) requests landed inside a micro-step")
        }

        // MARK: Invariant 4

        @Test("invariant4_yieldingAfterEveryPieceWithServingBetweenLeavesAdapterBitIdentical")
        func servingBetweenPiecesIsBitIdentical() throws {
            let config = TrainingConfig(
                maxTokens: 32, accumulation: 2, learningRate: 0.02, seed: 5, epochs: 1)
            let steps = 6
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let plain = AdapterID("plain"), busy = AdapterID("busy")
            try Self.makeAdapter(bank, plain, seed: 77)
            try Self.makeAdapter(bank, busy, seed: 77)
            let examples = Tiny.examples(12)

            let t1 = try Trainer(
                base: base, bank: bank, adapter: plain, examples: examples, config: config)
            for _ in 0 ..< steps {
                _ = try #require(try t1.advance(shouldYield: { false }))
            }

            let expected = (0 ..< 3).map { Tiny.logits(base, Tiny.prompt($0)) }
            let t2 = try Trainer(
                base: base, bank: bank, adapter: busy, examples: examples, config: config)
            var calls = 0
            for _ in 0 ..< steps {
                while true {
                    let report = try t2.advance(shouldYield: { true })
                    calls += 1
                    try #require(calls <= steps * Self.piecesPerMicroStep, "advance made no progress")
                    if report != nil { break }
                    #expect(!Tiny.module(base).training, "the model was left in training mode between pieces")
                    try bank.setActive(nil)
                    let i = calls % 3
                    #expect(Tiny.same(Tiny.logits(base, Tiny.prompt(i)), expected[i]),
                        "serving logits changed while a micro-step was suspended")
                    try bank.setActive(plain)
                    _ = Tiny.logits(base, Tiny.prompt(i + 50))
                    try bank.setActive(nil)
                }
            }
            #expect(calls == steps * Self.piecesPerMicroStep, "calls: \(calls)")

            let a = try bank.parameters(of: plain), b = try bank.parameters(of: busy)
            try #require(!a.isEmpty)
            #expect(Set(a.keys) == Set(b.keys))
            for (key, x) in a {
                #expect(Tiny.same(x, b[key]!), "\(key) differs after interleaving, by \(Tiny.maxAbsDiff(x, b[key]!))")
            }
        }

        // MARK: microStep() is advance { false }

        @Test("microStepEqualsAdvanceWithoutYielding")
        func microStepEqualsAdvance() throws {
            let config = TrainingConfig(
                maxTokens: 32, accumulation: 2, learningRate: 0.02, seed: 5, epochs: 1)
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let viaMicro = AdapterID("micro"), viaAdvance = AdapterID("advance")
            try Self.makeAdapter(bank, viaMicro, seed: 41)
            try Self.makeAdapter(bank, viaAdvance, seed: 41)
            let examples = Tiny.examples(12)
            let t1 = try Trainer(
                base: base, bank: bank, adapter: viaMicro, examples: examples, config: config)
            let t2 = try Trainer(
                base: base, bank: bank, adapter: viaAdvance, examples: examples, config: config)

            for step in 1 ... 5 {
                let m = try t1.microStep()
                let a = try #require(try t2.advance(shouldYield: { false }), "step \(step) yielded")
                #expect(m.loss == a.loss, "step \(step) loss \(m.loss) vs \(a.loss)")
                #expect(m.tokens == a.tokens)
                #expect(m.optimizerUpdated == a.optimizerUpdated)
                #expect(m.pieces == Self.piecesPerMicroStep, "microStep pieces \(m.pieces)")
                #expect(a.pieces == Self.piecesPerMicroStep, "advance pieces \(a.pieces)")
                for r in [m, a] {
                    #expect(r.longestPieceNanos > 0 && r.longestPieceNanos <= r.durationNanos)
                    #expect(r.startNanos <= r.endNanos && r.durationNanos > 0)
                }
                #expect(t1.microSteps == t2.microSteps)
                #expect(t1.optimizerUpdates == t2.optimizerUpdates)
            }

            let x = try bank.parameters(of: viaMicro), y = try bank.parameters(of: viaAdvance)
            try #require(!x.isEmpty)
            #expect(Set(x.keys) == Set(y.keys))
            for (key, value) in x {
                #expect(Tiny.same(value, y[key]!), "\(key) differs, by \(Tiny.maxAbsDiff(value, y[key]!))")
            }
        }

        // MARK: Yielding and resuming

        @Test("advanceReturnsNilExactlyWhenItYieldedAndResumesWhereItStopped")
        func advanceYieldsAndResumes() throws {
            let config = TrainingConfig(
                maxTokens: 32, accumulation: 1, learningRate: 0.02, seed: 5, epochs: 1)
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try Self.makeAdapter(bank, id, seed: 13)
            let before = Tiny.snapshot(try bank.arrays(of: id))
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Tiny.examples(3), config: config)

            // Yield after every third piece. shouldYield is asked once per piece boundary, so
            // the number of asks in a call that returned nil is the number of pieces it ran.
            // 19 pieces: six calls of 3 pieces return nil, the seventh runs the update piece
            // alone (no boundary to ask at) and returns the report; the end of a
            // micro-step is not a boundary to ask at.
            var asked = 0
            var nilCalls = 0
            var report: MicroStepReport?
            while report == nil {
                var askedInCall = 0
                let out = try trainer.advance(shouldYield: {
                    askedInCall += 1
                    return askedInCall % 3 == 0
                })
                asked += askedInCall
                if let out {
                    report = out
                } else {
                    nilCalls += 1
                    #expect(askedInCall == 3, "a yielding call ran \(askedInCall) pieces, expected 3")
                    #expect(trainer.microSteps == 0, "a suspended micro-step was counted as done")
                    #expect(trainer.optimizerUpdates == 0)
                    let now = try bank.arrays(of: id)
                    for (key, was) in before {
                        #expect(Tiny.same(was, now[key]!), "\(key) changed before the micro-step ended")
                    }
                }
                try #require(nilCalls <= Self.piecesPerMicroStep, "advance made no progress")
            }
            #expect(nilCalls == 6, "yielded \(nilCalls) times")
            #expect(asked == 18, "asked \(asked) times across the calls")
            let done = try #require(report)
            #expect(done.pieces == Self.piecesPerMicroStep, "pieces \(done.pieces)")
            #expect(done.optimizerUpdated)
            #expect(trainer.microSteps == 1)
            #expect(trainer.optimizerUpdates == 1)
            let after = try bank.arrays(of: id)
            #expect(before.contains { key, was in !Tiny.same(was, after[key]!) }, "the adapter did not move")

            // A call that never yields finishes a whole micro-step and returns its report.
            let next = try trainer.advance(shouldYield: { false })
            #expect(next != nil, "advance returned nil without yielding")
            #expect(trainer.microSteps == 2)
        }
    }
}
