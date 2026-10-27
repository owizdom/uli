// Spec 0001 section 7, tests A3 and A5, on ~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp.
// A1 and A2 are long benchmark runs in uli-bench, not tests.

import Foundation
import MLX
import Testing
import ULINode

extension AcceptanceSuite {
    @Suite("Real model")
    struct RealModel {
        @Test("A3_trainerAddsAtMostOneGBPeakAndNoCopyOfTheBase")
        func trainerMemory() async throws {
            let base = try await Real.load()
            let bank = try AdapterBank(base: base)
            let requests = Real.requests(base, maxTokens: 64).prefix(4)

            // Serving only.
            Memory.clearCache()
            GPU.resetPeakMemory()
            try await Real.withScheduler(base: base, bank: bank) { s in
                for r in requests { _ = try await s.submit(r).value() }
            }
            Memory.clearCache()
            let servingActive = Memory.activeMemory
            let servingPeak = Memory.peakMemory

            // Serving plus an attached trainer, past its first optimizer update.
            let id = AdapterID("a3")
            try bank.create(id, config: AdapterConfig(), seed: 1)
            let adapterBytes = try bank.parameters(of: id).values.reduce(0) { $0 + $1.nbytes }
            let config = TrainingConfig(accumulation: 2, epochs: 1000)
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Real.trainingExamples,
                config: config)
            Memory.clearCache()
            let attachedActive = Memory.activeMemory
            GPU.resetPeakMemory()
            try await Real.withScheduler(base: base, bank: bank) { s in
                s.attach(trainer)
                for r in requests { _ = try await s.submit(r).value() }
                let updated = await Real.waitUntil(timeout: 600) { trainer.optimizerUpdates >= 1 }
                try #require(updated, "no optimizer update within 600 s")
                s.detachJob()
            }
            Memory.clearCache()
            let trainingActive = Memory.activeMemory
            let trainingPeak = Memory.peakMemory

            let gb = 1_000_000_000
            let mib64 = 64 * 1024 * 1024
            // Adam keeps two moment arrays per parameter.
            let optimizerBytes = 2 * adapterBytes
            #expect(
                attachedActive - servingActive <= adapterBytes + optimizerBytes + mib64,
                "attach added \(attachedActive - servingActive) B, adapter \(adapterBytes) B")
            #expect(
                trainingActive - servingActive <= adapterBytes + optimizerBytes + mib64,
                "active grew by \(trainingActive - servingActive) B after training")
            #expect(
                trainingPeak - servingPeak <= gb,
                "peak grew by \(trainingPeak - servingPeak) B (serving \(servingPeak), training \(trainingPeak))"
            )
        }

        @Test("A5_first64TokensIdenticalWithTrainerAttachedMidJob")
        func baseOutputsUnaffectedByTrainer() async throws {
            let base = try await Real.load()
            let bank = try AdapterBank(base: base)
            let requests = Real.requests(base, maxTokens: 64)
            try #require(requests.count == 20)

            let baseline = try await Real.withScheduler(base: base, bank: bank) { s in
                var out: [[Int]] = []
                for r in requests { out.append(try await s.submit(r).value().tokens) }
                return out
            }

            let id = AdapterID("a5")
            try bank.create(id, config: AdapterConfig(), seed: 1)
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Real.trainingExamples,
                config: TrainingConfig(maxTokens: 64, accumulation: 2, epochs: 1000))
            let withTrainer = try await Real.withScheduler(base: base, bank: bank) { s in
                s.attach(trainer)
                let warm = await Real.waitUntil(timeout: 600) { s.microStepReports.count >= 2 }
                try #require(warm, "the job never trained in the gaps")
                var out: [[Int]] = []
                for r in requests { out.append(try await s.submit(r).value().tokens) }
                s.detachJob()
                return out
            }

            try #require(!trainer.isFinished)
            #expect(trainer.microSteps >= 2)
            for i in 0 ..< requests.count {
                #expect(baseline[i].count == 64, "prompt \(i): baseline length \(baseline[i].count)")
                #expect(
                    Array(withTrainer[i].prefix(64)) == Array(baseline[i].prefix(64)),
                    "prompt \(i) differs with a trainer attached")
            }
        }
    }
}
