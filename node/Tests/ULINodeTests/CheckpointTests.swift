// Design 0005 section 10.5, NC1 to NC6: trainer checkpoint and resume on the tiny model.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("Checkpoint")
    struct CheckpointTests {
        static let rank4 = AdapterConfig(rank: 4)
        static let job = "job-1"

        static let config = TrainingConfig(
            maxTokens: 64, accumulation: 2, learningRate: 1e-3, seed: 5, epochs: 3)

        /// An adapter with `a` from `seed` and a non-zero `b`, so every array gets a gradient.
        static func makeAdapter(
            _ bank: AdapterBank, _ id: AdapterID, seed: UInt64, config: AdapterConfig = rank4
        ) throws {
            try bank.create(id, config: config, seed: seed)
            var arrays = try bank.arrays(of: id)
            let keys = arrays.keys.filter { $0.hasSuffix(".lora_b") }.sorted()
            let splits = MLXRandom.split(key: MLXRandom.key(seed &+ 1000), into: max(keys.count, 1))
            for (key, split) in zip(keys, splits) {
                arrays[key] = MLXRandom.normal(arrays[key]!.shape, key: split) * 0.05
            }
            eval(Array(arrays.values))
            try bank.replace(id, arrays: arrays)
        }

        static func makeTrainer(
            _ base: BaseModel, adapter name: String = "t", examples: Int = 8,
            config: TrainingConfig = config, adapterConfig: AdapterConfig = rank4
        ) throws -> (AdapterBank, Trainer) {
            // A model holds one adapter bank, so each trainer gets its own copy of the seeded
            // tiny base; every copy has the same weights as `base`.
            let own = try Tiny.makeBase()
            let bank = try AdapterBank(base: own)
            try makeAdapter(bank, AdapterID(name), seed: 2, config: adapterConfig)
            let trainer = try Trainer(
                base: own, bank: bank, adapter: AdapterID(name),
                examples: Tiny.examples(examples), config: config)
            return (bank, trainer)
        }

        static func run(_ trainer: Trainer, _ steps: Int) throws -> [Float] {
            try (0 ..< steps).map { _ in try trainer.microStep().loss }
        }

        static func message(_ error: Error) -> String { "\(error)" }

        /// Runs `body` and returns the `ULIError.checkpoint` message it throws, or nil.
        static func checkpointFailure(_ body: () throws -> Void) -> String? {
            do { try body() } catch ULIError.checkpoint(let message) { return message } catch {}
            return nil
        }

        static func tempURL() -> URL {
            FileManager.default.temporaryDirectory
                .appendingPathComponent("uli-checkpoint-\(UUID().uuidString).safetensors")
        }

        static func bitwiseEqual(_ a: [String: MLXArray], _ b: [String: MLXArray]) -> Bool {
            Set(a.keys) == Set(b.keys) && a.allSatisfy { Tiny.same($0.value, b[$0.key]!) }
        }

        static func bitwiseEqual(_ a: [String: [MLXArray]], _ b: [String: [MLXArray]]) -> Bool {
            Set(a.keys) == Set(b.keys)
                && a.allSatisfy { key, left in
                    let right = b[key]!
                    return left.count == right.count
                        && zip(left, right).allSatisfy { Tiny.same($0, $1) }
                }
        }

        // MARK: NC1

        @Test("NC1_adamWStateRestoredThroughNewStateAndUpdateInternalContinuesBitIdentically")
        func nc1RestoredAdamWStateContinuesBitIdentically() throws {
            let optimizer = AdamW(learningRate: 1e-3, biasCorrection: true)
            let key = MLXRandom.key(11)
            let parts = MLXRandom.split(key: key, into: 8)
            var parameter = MLXRandom.normal([64, 8], key: parts[0])
            var state = optimizer.newState(parameter: parameter)
            for i in 1 ... 4 {
                let gradient = MLXRandom.normal([64, 8], key: parts[i])
                (parameter, state) = optimizer.applySingle(
                    gradient: gradient, parameter: parameter, state: state)
            }
            eval(parameter)
            eval(state.innerState())
            let saved = state.innerState().map { $0 + 0 }
            eval(saved)

            let restored = optimizer.newState(parameter: parameter)
            let target = restored.innerState()
            try #require(target.count == 3 && saved.count == 3)
            for (slot, value) in zip(target, saved) { slot._updateInternal(value) }
            eval(restored.innerState())

            for (a, b) in zip(restored.innerState(), saved) {
                #expect(Tiny.same(a, b), "restored array differs from the saved one")
            }
            #expect(restored.innerState()[2].dtype == .int32)
            #expect(saved[2].dtype == .int32)

            var parameterA = parameter
            var parameterB = parameter + 0
            var stateA = state
            var stateB = restored
            for (index, rate) in [Float(1e-3), 5e-4, 1e-4].enumerated() {
                optimizer.learningRate = rate
                let gradient = MLXRandom.normal([64, 8], key: parts[5 + index])
                (parameterA, stateA) = optimizer.applySingle(
                    gradient: gradient, parameter: parameterA, state: stateA)
                (parameterB, stateB) = optimizer.applySingle(
                    gradient: gradient, parameter: parameterB, state: stateB)
                eval(parameterA, parameterB)
                eval(stateA.innerState() + stateB.innerState())
                #expect(Tiny.same(parameterA, parameterB), "parameter differs at update \(index + 5)")
                for (a, b) in zip(stateA.innerState(), stateB.innerState()) {
                    #expect(Tiny.same(a, b), "state differs at update \(index + 5)")
                }
            }
        }

        // MARK: NC2

        @Test("NC2_checkpointAfterTenMicroStepsRoundTripsThroughWriteAndRead")
        func nc2WriteReadRoundTrip() throws {
            let base = try Tiny.makeBase()
            let (_, trainer) = try Self.makeTrainer(base)
            _ = try Self.run(trainer, 10)
            let checkpoint = try trainer.checkpoint(job: Self.job)
            let url = Self.tempURL()
            defer { try? FileManager.default.removeItem(at: url) }
            try checkpoint.write(to: url)
            let read = try TrainerCheckpoint.read(from: url)

            #expect(read.microSteps == 10)
            #expect(read.updates == 5)
            #expect(read.examples == 8)
            #expect(read.config == Self.config)
            #expect(read.job == Self.job)
            #expect(!read.adapter.isEmpty)
            #expect(Set(read.adapter.keys) == Set(checkpoint.adapter.keys))
            #expect(Set(read.moments.keys) == Set(checkpoint.adapter.keys))
            #expect(Self.bitwiseEqual(read.adapter, checkpoint.adapter))
            #expect(Self.bitwiseEqual(read.moments, checkpoint.moments))
            for (key, array) in read.adapter {
                #expect(array.dtype == checkpoint.adapter[key]!.dtype, "\(key) dtype")
                #expect(array.shape == checkpoint.adapter[key]!.shape, "\(key) shape")
            }
            for (key, arrays) in read.moments {
                #expect(arrays.count == 3, "\(key) holds m, v and step")
                #expect(arrays[2].dtype == .int32, "\(key) step dtype")
            }

            let (arrays, metadata) = try loadArraysAndMetadata(url: url)
            #expect(metadata["format"] == "uli-checkpoint")
            #expect(metadata["version"] == "1")
            #expect(arrays.keys.contains { $0.hasPrefix("adapter/") })
            #expect(arrays.keys.contains { $0.hasPrefix("m/") })
            #expect(arrays.keys.contains { $0.hasPrefix("v/") })
            #expect(arrays.keys.contains { $0.hasPrefix("step/") })
        }

        @Test("C2_aCheckpointWithoutTokensReadsAsZeroWithTheRestIntact")
        func c2NoTokensKeyReadsAsZero() throws {
            let base = try Tiny.makeBase()
            let (_, trainer) = try Self.makeTrainer(base)
            _ = try Self.run(trainer, 4)
            var checkpoint = try trainer.checkpoint(job: Self.job)
            checkpoint.tokens = 777
            let written = Self.tempURL()
            let legacy = Self.tempURL()
            defer {
                try? FileManager.default.removeItem(at: written)
                try? FileManager.default.removeItem(at: legacy)
            }
            try checkpoint.write(to: written)
            let withKey = try TrainerCheckpoint.read(from: written)
            #expect(withKey.tokens == 777)

            let (arrays, metadata) = try loadArraysAndMetadata(url: written)
            #expect(metadata["tokens"] == "777")
            var stripped = metadata
            stripped["tokens"] = nil
            try save(arrays: arrays, metadata: stripped, url: legacy)
            #expect(try loadArraysAndMetadata(url: legacy).1["tokens"] == nil)

            let read = try TrainerCheckpoint.read(from: legacy)
            #expect(read.tokens == 0)
            #expect(read.microSteps == 4)
            #expect(read.updates == 2)
            #expect(read.examples == 8)
            #expect(read.config == Self.config)
            #expect(read.job == Self.job)
            #expect(Self.bitwiseEqual(read.adapter, checkpoint.adapter))
            #expect(Self.bitwiseEqual(read.moments, checkpoint.moments))
        }

        // MARK: NC3

        @Test("NC3_resumedTrainingIsBitIdenticalToUninterruptedTraining")
        func nc3ResumeIsBitIdentical() throws {
            let base = try Tiny.makeBase()

            let (_, uninterrupted) = try Self.makeTrainer(base)
            let lossesA = try Self.run(uninterrupted, 24)
            let finalA = try uninterrupted.checkpoint(job: Self.job)

            let url = Self.tempURL()
            defer { try? FileManager.default.removeItem(at: url) }
            var lossesB: [Float]
            do {
                let (_, first) = try Self.makeTrainer(base)
                lossesB = try Self.run(first, 10)
                try first.checkpoint(job: Self.job).write(to: url)
            }
            let (bank, resumed) = try Self.makeTrainer(base)
            try bank.replace(
                AdapterID("t"),
                arrays: try bank.arrays(of: AdapterID("t")).mapValues { $0 * 0 })
            try resumed.restore(try TrainerCheckpoint.read(from: url))
            #expect(resumed.microSteps == 10)
            #expect(resumed.optimizerUpdates == 5)
            lossesB += try Self.run(resumed, 14)
            let finalB = try resumed.checkpoint(job: Self.job)

            #expect(lossesB.count == 24)
            #expect(
                lossesB[10...].map(\.bitPattern) == lossesA[10...].map(\.bitPattern),
                "losses of micro-steps 11 to 24 differ")
            #expect(Self.bitwiseEqual(finalB.adapter, finalA.adapter))
            #expect(Self.bitwiseEqual(finalB.moments, finalA.moments))
            #expect(uninterrupted.optimizerUpdates == 12)
            #expect(resumed.optimizerUpdates == 12)
        }

        // MARK: NC4

        @Test("NC4_checkpointIsRefusedBetweenMicroStepsOfOneUpdate")
        func nc4CheckpointOnlyAtUpdateBoundaries() throws {
            let base = try Tiny.makeBase()
            let (_, trainer) = try Self.makeTrainer(base)
            _ = try Self.run(trainer, 9)
            let message = Self.checkpointFailure { _ = try trainer.checkpoint(job: Self.job) }
            #expect(message?.contains("boundary") == true, "got \(String(describing: message))")
            #expect(!trainer.isAtUpdateBoundary)
            _ = try Self.run(trainer, 1)
            #expect(trainer.isAtUpdateBoundary)
            let checkpoint = try trainer.checkpoint(job: Self.job)
            #expect(checkpoint.microSteps == 10)
            #expect(checkpoint.updates == 5)
        }

        // MARK: NC5

        @Test("NC5_aRejectedRestoreNamesTheCheckAndLeavesTheTrainerAsBuilt")
        func nc5FailedRestoreLeavesTrainerUnchanged() throws {
            let base = try Tiny.makeBase()
            let (_, donor) = try Self.makeTrainer(base)
            _ = try Self.run(donor, 10)
            let good = try donor.checkpoint(job: Self.job)

            func attempt(
                _ name: String, examples: Int = 8, config: TrainingConfig = Self.config,
                adapterConfig: AdapterConfig = Self.rank4, microStepsFirst: Int = 0,
                checkpoint: TrainerCheckpoint, expecting word: String
            ) throws {
                let (bank, trainer) = try Self.makeTrainer(
                    base, examples: examples, config: config, adapterConfig: adapterConfig)
                _ = try Self.run(trainer, microStepsFirst)
                let before = Tiny.snapshot(try bank.arrays(of: AdapterID("t")))
                let message = Self.checkpointFailure { try trainer.restore(checkpoint) }
                #expect(
                    message?.contains(word) == true,
                    "\(name): expected a checkpoint error naming \(word), got \(String(describing: message))")
                #expect(trainer.microSteps == microStepsFirst, "\(name): micro-steps changed")
                #expect(trainer.optimizerUpdates == microStepsFirst / 2, "\(name): updates changed")
                #expect(
                    Self.bitwiseEqual(try bank.arrays(of: AdapterID("t")), before),
                    "\(name): arrays changed")
            }

            try attempt("examples", examples: 7, checkpoint: good, expecting: "examples")

            var otherConfig = Self.config
            otherConfig.epochs = 2
            try attempt("config", config: otherConfig, checkpoint: good, expecting: "config")

            let (_, small) = try Self.makeTrainer(base, adapterConfig: AdapterConfig(rank: 2))
            _ = try Self.run(small, 10)
            let wrongShape = try small.checkpoint(job: Self.job)
            try attempt(
                "shape", adapterConfig: AdapterConfig(rank: 8), checkpoint: wrongShape,
                expecting: "shape")

            try attempt("started", microStepsFirst: 1, checkpoint: good, expecting: "started")

            let url = Self.tempURL()
            defer { try? FileManager.default.removeItem(at: url) }
            try good.write(to: url)
            let (arrays, metadata) = try loadArraysAndMetadata(url: url)
            var edited = metadata
            edited["version"] = "2"
            try save(arrays: arrays, metadata: edited, url: url)
            let (bank, trainer) = try Self.makeTrainer(base)
            let before = Tiny.snapshot(try bank.arrays(of: AdapterID("t")))
            let message = Self.checkpointFailure {
                try trainer.restore(try TrainerCheckpoint.read(from: url))
            }
            #expect(
                message?.contains("version") == true,
                "version: got \(String(describing: message))")
            #expect(trainer.microSteps == 0)
            #expect(Self.bitwiseEqual(try bank.arrays(of: AdapterID("t")), before))
        }

        // MARK: NC6

        @Test("NC6_aSuspendedMicroStepDoesNotChangeTheCheckpoint")
        func nc6SuspendedMicroStepLeavesCheckpointUnchanged() throws {
            let base = try Tiny.makeBase()
            let (_, trainer) = try Self.makeTrainer(base)
            _ = try Self.run(trainer, 10)
            let before = try trainer.checkpoint(job: Self.job)
            let kept = (
                adapter: Tiny.snapshot(before.adapter),
                moments: before.moments.mapValues { Tiny.snapshot(Dictionary(uniqueKeysWithValues: $0.enumerated().map { (String($0.offset), $0.element) })) }
            )

            for _ in 0 ..< 3 { #expect(try trainer.advance(shouldYield: { true }) == nil) }
            try #require(trainer.isSuspended)

            let after = try trainer.checkpoint(job: Self.job)
            #expect(after.microSteps == before.microSteps)
            #expect(after.updates == before.updates)
            #expect(after.examples == before.examples)
            #expect(after.config == before.config)
            #expect(Self.bitwiseEqual(after.adapter, kept.adapter))
            #expect(Self.bitwiseEqual(after.moments, before.moments))
            #expect(after.moments.mapValues { $0.count } == kept.moments.mapValues { $0.count })
        }
    }
}
