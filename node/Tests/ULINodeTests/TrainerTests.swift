// Design 0001 invariants 4 to 6 against Trainer, and the end of a job.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import MLX
import ULINode

extension NodeSuite {
    @Suite("Trainer")
    struct TrainerTests {
        static let rank4 = AdapterConfig(rank: 4)

        static func setup(
            adapters: [String] = ["a"], examples: Int = 12, config: TrainingConfig
        ) throws -> (BaseModel, AdapterBank, Trainer) {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            for (i, name) in adapters.enumerated() {
                try bank.create(AdapterID(name), config: rank4, seed: UInt64(10 + i))
            }
            let trainer = try Trainer(
                base: base, bank: bank, adapter: AdapterID(adapters[0]),
                examples: Tiny.examples(examples), config: config)
            return (base, bank, trainer)
        }

        @Test("invariant4_microStepEvaluatesEverythingBeforeReturning")
        func microStepEvaluatesBeforeReturning() throws {
            let (base, bank, trainer) = try Self.setup(
                config: TrainingConfig(maxTokens: 16, accumulation: 1, learningRate: 0.01, epochs: 1))
            let model = Tiny.module(base)
            for _ in 0 ..< 3 {
                let report = try trainer.microStep()
                #expect(report.optimizerUpdated)
                #expect(report.loss.isFinite)
                for (key, array) in try bank.parameters(of: AdapterID("a")) {
                    #expect(isEvaluated(array), "\(key) is still lazy after microStep returned")
                }
                for (key, array) in model.parameters().flattened() {
                    #expect(isEvaluated(array), "\(key) is still lazy after microStep returned")
                }
            }
        }

        @Test("invariant4_microStepRestoresEvalMode")
        func microStepRestoresEvalMode() throws {
            let (base, _, trainer) = try Self.setup(
                config: TrainingConfig(maxTokens: 16, accumulation: 2, epochs: 1))
            #expect(!Tiny.module(base).training)
            _ = try trainer.microStep()
            #expect(!Tiny.module(base).training, "serving needs eval mode and the kernel path")
        }

        @Test("invariant4_optimizerUpdatesEveryAccumulationMicroSteps")
        func updatesEveryAccumulationMicroSteps() throws {
            let accumulation = 3
            let (_, _, trainer) = try Self.setup(
                examples: 16,
                config: TrainingConfig(
                    maxTokens: 16, accumulation: accumulation, learningRate: 0.01, epochs: 2))
            for step in 1 ... 7 {
                try #require(!trainer.isFinished)
                let report = try trainer.microStep()
                #expect(report.optimizerUpdated == (step % accumulation == 0), "step \(step)")
                #expect(trainer.microSteps == step)
                #expect(trainer.optimizerUpdates == step / accumulation)
                #expect(report.tokens > 0 && report.tokens <= 16, "tokens \(report.tokens)")
                #expect(report.loss.isFinite)
                #expect(report.durationNanos > 0)
            }
        }

        @Test("invariant5_baseNeverChangesAndOnlyTheActiveAdapterTrains")
        func onlyTheActiveAdapterTrains() throws {
            let (base, bank, trainer) = try Self.setup(
                adapters: ["a", "b"], examples: 12,
                config: TrainingConfig(maxTokens: 16, accumulation: 2, learningRate: 0.05, epochs: 1))
            let model = Tiny.module(base)
            let baseBefore = Tiny.snapshot(model)
            let aBefore = Tiny.snapshot(try bank.parameters(of: AdapterID("a")))
            let bBefore = Tiny.snapshot(try bank.parameters(of: AdapterID("b")))

            for _ in 0 ..< 6 { _ = try trainer.microStep() }

            // Keys present before any training are base arrays (adapter arrays are
            // reached through bank.parameters); each must be bit-identical.
            let after = model.parameters().flattened()
            for (key, array) in after {
                if let was = baseBefore[key] {
                    #expect(Tiny.same(was, array), "base array \(key) changed")
                }
            }

            let aAfter = try bank.parameters(of: AdapterID("a"))
            #expect(Set(aAfter.keys) == Set(aBefore.keys))
            #expect(
                aBefore.contains { key, was in !Tiny.same(was, aAfter[key]!) },
                "the trained adapter did not move")
            let bAfter = try bank.parameters(of: AdapterID("b"))
            for (key, was) in bBefore {
                #expect(Tiny.same(was, bAfter[key]!), "idle adapter array \(key) changed")
            }
        }

        @Test("invariant6_interleavedServingLeavesTrainingUnchanged")
        func interleavedServingLeavesTrainingUnchanged() throws {
            let config = TrainingConfig(
                maxTokens: 16, accumulation: 2, learningRate: 0.02, seed: 5, epochs: 1)
            let steps = 8

            // Same base weights, same adapter seed, same data and order in both runs.
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let plain = AdapterID("plain"), busy = AdapterID("busy")
            try bank.create(plain, config: Self.rank4, seed: 77)
            try bank.create(busy, config: Self.rank4, seed: 77)
            let examples = Tiny.examples(12)

            let t1 = try Trainer(
                base: base, bank: bank, adapter: plain, examples: examples, config: config)
            for _ in 0 ..< steps { _ = try t1.microStep() }

            let t2 = try Trainer(
                base: base, bank: bank, adapter: busy, examples: examples, config: config)
            for i in 0 ..< steps {
                // A serving step: base requests and an adapter request, in eval mode.
                try bank.setActive(nil)
                _ = Tiny.logits(base, Tiny.prompt(i))
                try bank.setActive(plain)
                _ = Tiny.logits(base, Tiny.prompt(i + 100))
                try bank.setActive(nil)
                _ = try t2.microStep()
            }

            let a = try bank.parameters(of: plain), b = try bank.parameters(of: busy)
            try #require(!a.isEmpty)
            #expect(Set(a.keys) == Set(b.keys))
            for (key, x) in a {
                #expect(Tiny.maxAbsDiff(x, b[key]!) <= 1e-6, "\(key) differs after interleaving")
            }
        }

        @Test("jobFinished_microStepThrowsAfterDataIsExhausted")
        func microStepThrowsJobFinished() throws {
            let (_, _, trainer) = try Self.setup(
                examples: 3, config: TrainingConfig(maxTokens: 64, accumulation: 2, epochs: 1))
            var guardCount = 0
            while !trainer.isFinished && guardCount < 100 {
                _ = try trainer.microStep()
                guardCount += 1
            }
            try #require(trainer.isFinished, "3 examples, 1 epoch must finish within 100 micro-steps")
            #expect(trainer.microSteps == guardCount)
            #expect(throws: ULIError.jobFinished) { _ = try trainer.microStep() }
            #expect(trainer.microSteps == guardCount, "a refused micro-step is not counted")
        }

        @Test("jobFinished_everyEpochIsConsumedBeforeFinishing")
        func moreEpochsMeanMoreMicroSteps() throws {
            func total(epochs: Int) throws -> Int {
                let (_, _, trainer) = try Self.setup(
                    examples: 4, config: TrainingConfig(maxTokens: 64, accumulation: 2, epochs: epochs))
                while !trainer.isFinished && trainer.microSteps < 1000 { _ = try trainer.microStep() }
                return trainer.microSteps
            }
            let one = try total(epochs: 1), three = try total(epochs: 3)
            #expect(one > 0)
            #expect(three == 3 * one)
        }
    }
}
