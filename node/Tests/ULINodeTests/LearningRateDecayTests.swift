// Track F10: linear learning-rate decay over the last epochs of a job.
//
// The rate of the update applied by micro-step `step` (1-based, the micro-step whose end
// triggers the update) is
//   base                                                    if step <= decayStart or decayStart >= totalSteps
//   base * Float(totalSteps - step + 1) / Float(totalSteps - decayStart)    otherwise
// with totalSteps = sequences * epochs and decayStart = sequences * (epochs - decayEpochs).
// The first decayed update therefore uses base, the rate falls linearly, and the last update
// uses base / Float(totalSteps - decayStart), never 0. decayEpochs 0 keeps a constant rate.

import Foundation
import MLX
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("LearningRateDecay")
    struct LearningRateDecayTests {
        static let rank4 = AdapterConfig(rank: 4)

        // MARK: Helpers

        /// Relative comparison for rates that may be computed in a different float order.
        static func close(_ a: Float, _ b: Float, rel: Float = 1e-5) -> Bool {
            abs(a - b) <= rel * max(abs(a), abs(b))
        }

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

        /// One base model and one bank holding an identical adapter (same seed) per name.
        static func rig(adapters: [String]) throws -> (BaseModel, AdapterBank) {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            for name in adapters { try makeAdapter(bank, AdapterID(name), seed: 77) }
            return (base, bank)
        }

        static func runAll(_ trainer: Trainer) throws -> [MicroStepReport] {
            var reports: [MicroStepReport] = []
            while !trainer.isFinished && reports.count < 200 {
                reports.append(try trainer.microStep())
            }
            return reports
        }

        // MARK: Trainer.learningRate, the pure schedule

        @Test("learningRate_knownValuesOnA30StepRunDecayingFromStep20")
        func knownValues() {
            let base: Float = 1e-4
            let total = 30
            let start = 20
            func rate(_ step: Int) -> Float {
                Trainer.learningRate(base: base, step: step, totalSteps: total, decayStart: start)
            }

            // Before and at decayStart the rate is base, exactly.
            for step in [1, 10, 20] {
                #expect(rate(step) == base, "step \(step) is not in the decay")
            }
            // The first decayed update still uses base.
            #expect(Self.close(rate(21), base), "step 21 gave \(rate(21)), expected \(base)")
            let sixTenths: Float = base * 6 / 10
            #expect(Self.close(rate(25), sixTenths), "step 25 gave \(rate(25)), expected \(sixTenths)")
            // The last update is base over the number of decayed steps, never 0.
            let tenth: Float = base / 10
            #expect(Self.close(rate(30), tenth), "step 30 gave \(rate(30)), expected \(tenth)")
            #expect(rate(30) > 0)

            // Every decayed step on the line base * (31 - step) / 10, strictly decreasing.
            var previous = rate(21)
            for step in 21 ... 30 {
                let remaining = Float(31 - step)
                let want: Float = base * remaining / 10
                let got = rate(step)
                #expect(Self.close(got, want), "step \(step) gave \(got), expected \(want)")
                #expect(got <= base, "step \(step) exceeds base")
                if step > 21 {
                    #expect(got < previous, "step \(step) did not fall: \(got) after \(previous)")
                }
                previous = got
            }
        }

        @Test("learningRate_noDecayWhenDecayStartReachesTotalSteps")
        func noDecayWhenDecayStartIsTotal() {
            let base: Float = 1e-4
            for step in 1 ... 30 {
                let atTotal = Trainer.learningRate(
                    base: base, step: step, totalSteps: 30, decayStart: 30)
                #expect(atTotal == base, "decayStart == totalSteps, step \(step) gave \(atTotal)")
                let beyond = Trainer.learningRate(
                    base: base, step: step, totalSteps: 30, decayStart: 45)
                #expect(beyond == base, "decayStart > totalSteps, step \(step) gave \(beyond)")
            }
        }

        @Test("learningRate_decayFromTheFirstStepRunsFromBaseDownToBaseOverTotal")
        func decayFromTheFirstStep() {
            let base: Float = 1e-4
            func rate(_ step: Int) -> Float {
                Trainer.learningRate(base: base, step: step, totalSteps: 30, decayStart: 0)
            }
            #expect(Self.close(rate(1), base), "step 1 gave \(rate(1))")
            let thirtieth: Float = base / 30
            #expect(Self.close(rate(30), thirtieth), "step 30 gave \(rate(30)), expected \(thirtieth)")
            var previous = rate(1)
            for step in 2 ... 30 {
                let got = rate(step)
                #expect(got < previous, "step \(step) did not fall: \(got) after \(previous)")
                #expect(got > 0)
                previous = got
            }
        }

        // MARK: Defaults

        @Test("defaults_decayEpochsIsZeroAndTheReportRateIsNil")
        func defaults() {
            #expect(TrainingConfig().decayEpochs == 0)
            #expect(TrainingConfig(decayEpochs: 2).decayEpochs == 2)
            #expect(TrainingConfig(decayEpochs: 1) != TrainingConfig())
            var report = MicroStepReport(loss: 0, tokens: 0, optimizerUpdated: false, durationNanos: 1)
            #expect(report.learningRate == nil)
            report.learningRate = 0.5
            #expect(report.learningRate == 0.5)
        }

        // MARK: Reports of a decaying run

        @Test("trainer_everyReportCarriesTheScheduledRateAndTheLastIsBaseOverSequences")
        func reportsCarryTheScheduledRate() throws {
            let base: Float = 0.02
            let sequences = 4
            let epochs = 2
            let totalSteps = sequences * epochs
            let decayStart = sequences
            let (model, bank) = try Self.rig(adapters: ["a"])
            let trainer = try Trainer(
                base: model, bank: bank, adapter: AdapterID("a"),
                examples: Tiny.examples(sequences),
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 1, learningRate: base, seed: 5, epochs: 2,
                    decayEpochs: 1))

            let reports = try Self.runAll(trainer)
            #expect(reports.count == totalSteps)
            #expect(trainer.isFinished)
            for (index, report) in reports.enumerated() {
                let step = index + 1
                #expect(report.optimizerUpdated, "accumulation 1 updates at every step, step \(step)")
                let used = try #require(report.learningRate, "step \(step) reported no learning rate")
                let want = Trainer.learningRate(
                    base: base, step: step, totalSteps: totalSteps, decayStart: decayStart)
                #expect(Self.close(used, want), "step \(step) used \(used), schedule says \(want)")
            }

            // The stable epoch runs at base; the decay epoch ends at base / sequences.
            for report in reports.prefix(sequences) {
                let used = try #require(report.learningRate)
                #expect(Self.close(used, base), "stable epoch used \(used), expected \(base)")
            }
            let first = try #require(reports.first?.learningRate)
            let last = try #require(reports.last?.learningRate)
            let lastWant: Float = base / Float(sequences)
            #expect(Self.close(last, lastWant), "last update used \(last), expected \(lastWant)")
            #expect(last < first)
            #expect(last > 0)
        }

        @Test("trainer_decayWithAccumulationReportsTheRateOfTheMicroStepThatUpdates")
        func reportsUnderAccumulation() throws {
            let base: Float = 0.02
            let sequences = 4
            let epochs = 3
            let decayEpochs = 2
            let totalSteps = sequences * epochs
            let decayStart = sequences * (epochs - decayEpochs)
            let (model, bank) = try Self.rig(adapters: ["a"])
            let trainer = try Trainer(
                base: model, bank: bank, adapter: AdapterID("a"),
                examples: Tiny.examples(sequences),
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 2, learningRate: base, seed: 5, epochs: epochs,
                    decayEpochs: decayEpochs))

            let reports = try Self.runAll(trainer)
            #expect(reports.count == totalSteps)
            for (index, report) in reports.enumerated() {
                let step = index + 1
                #expect(report.optimizerUpdated == (step % 2 == 0), "step \(step)")
                if report.optimizerUpdated {
                    let used = try #require(report.learningRate, "step \(step) updated without a rate")
                    let want = Trainer.learningRate(
                        base: base, step: step, totalSteps: totalSteps, decayStart: decayStart)
                    #expect(Self.close(used, want), "step \(step) used \(used), schedule says \(want)")
                } else {
                    #expect(report.learningRate == nil, "step \(step) applied no update but has a rate")
                }
            }
            // The last update is base over the 8 decayed steps (12 total, decay from step 4).
            let last = try #require(reports.last?.learningRate)
            let lastWant: Float = base / 8
            #expect(Self.close(last, lastWant), "last update used \(last), expected \(lastWant)")
        }

        @Test("trainer_decayEpochsZeroKeepsTheConstantRateAndNonUpdatingStepsReportNil")
        func constantRateByDefault() throws {
            let base: Float = 0.02
            let (model, bank) = try Self.rig(adapters: ["a"])
            // decayEpochs is left at its default. 5 steps with accumulation 2: updates at
            // steps 2 and 4, and the final flush at step 5.
            let trainer = try Trainer(
                base: model, bank: bank, adapter: AdapterID("a"), examples: Tiny.examples(5),
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 2, learningRate: base, seed: 5, epochs: 1))

            let reports = try Self.runAll(trainer)
            let updated = [false, true, false, true, true]
            try #require(reports.count == updated.count, "got \(reports.count) reports")
            for (index, report) in reports.enumerated() {
                #expect(report.optimizerUpdated == updated[index], "step \(index + 1)")
                if updated[index] {
                    #expect(report.learningRate == base, "step \(index + 1) used \(String(describing: report.learningRate))")
                } else {
                    #expect(report.learningRate == nil, "step \(index + 1) applied no update but has a rate")
                }
            }
        }

        // MARK: What the rate does to the adapter

        @Test("trainer_theStableEpochsOfADecayedRunReplicateAConstantRateRun")
        func stableEpochReplicatesConstantRun() throws {
            let base: Float = 0.02
            let sequences = 4
            let (model, bank) = try Self.rig(adapters: ["constant", "decayed"])
            let constant = AdapterID("constant"), decayed = AdapterID("decayed")
            let examples = Tiny.examples(sequences)
            let initial = Tiny.snapshot(try bank.parameters(of: constant))

            // One epoch at a constant rate.
            let t1 = try Trainer(
                base: model, bank: bank, adapter: constant, examples: examples,
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 2, learningRate: base, seed: 5, epochs: 1))
            let finished = try Self.runAll(t1)
            try #require(finished.count == sequences)
            try #require(t1.isFinished)

            // Two epochs, the second decaying: stop after exactly the first, stable epoch.
            let t2 = try Trainer(
                base: model, bank: bank, adapter: decayed, examples: examples,
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 2, learningRate: base, seed: 5, epochs: 2,
                    decayEpochs: 1))
            var stable: [MicroStepReport] = []
            for _ in 0 ..< sequences { stable.append(try t2.microStep()) }
            #expect(t2.microSteps == sequences)
            #expect(!t2.isFinished, "the decay epoch must still be ahead")
            for report in stable where report.optimizerUpdated {
                let used = try #require(report.learningRate)
                #expect(Self.close(used, base), "the stable epoch used \(used), expected \(base)")
            }

            let a = try bank.parameters(of: constant), b = try bank.parameters(of: decayed)
            try #require(!a.isEmpty)
            try #require(
                initial.contains { key, was in !Tiny.same(was, a[key]!) },
                "the constant run did not move the adapter; the comparison would be vacuous")
            #expect(Set(a.keys) == Set(b.keys))
            for (key, x) in a {
                #expect(
                    Tiny.same(x, b[key]!),
                    "\(key) differs after the stable epoch, by \(Tiny.maxAbsDiff(x, b[key]!))")
            }
        }

        @Test("trainer_decayingTheLastEpochChangesTheFinalAdapter")
        func decayChangesTheFinalAdapter() throws {
            let base: Float = 0.02
            let sequences = 4
            let (model, bank) = try Self.rig(adapters: ["constant", "decayed"])
            let constant = AdapterID("constant"), decayed = AdapterID("decayed")
            let examples = Tiny.examples(sequences)
            let initial = Tiny.snapshot(try bank.parameters(of: constant))

            let t1 = try Trainer(
                base: model, bank: bank, adapter: constant, examples: examples,
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 1, learningRate: base, seed: 5, epochs: 2))
            let t2 = try Trainer(
                base: model, bank: bank, adapter: decayed, examples: examples,
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 1, learningRate: base, seed: 5, epochs: 2,
                    decayEpochs: 1))
            let constantReports = try Self.runAll(t1)
            let decayedReports = try Self.runAll(t2)
            try #require(constantReports.count == 2 * sequences)
            try #require(decayedReports.count == 2 * sequences)

            let a = try bank.parameters(of: constant), b = try bank.parameters(of: decayed)
            try #require(Set(a.keys) == Set(b.keys))
            try #require(
                initial.contains { key, was in !Tiny.same(was, a[key]!) },
                "the constant run did not move the adapter; the comparison would be vacuous")
            try #require(
                initial.contains { key, was in !Tiny.same(was, b[key]!) },
                "the decayed run did not move the adapter")
            var largest: Float = 0
            for (key, x) in a {
                #expect(Tiny.isFinite(b[key]!), "\(key) is not finite after the decayed run")
                largest = max(largest, Tiny.maxAbsDiff(x, b[key]!))
            }
            // The second decayed update runs at 3/4 of base, 0.005 less per element than the
            // constant run's, so the largest element difference is far above 1e-6.
            #expect(largest > 1e-6, "the decayed run ended where the constant run did: \(largest)")
        }
    }
}
