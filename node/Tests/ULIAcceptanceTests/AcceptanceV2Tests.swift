// Design 0004 section 11.4: A4, A5v2, A5b and A3v2 on ~/.uli/models/Qwen3.5-9B-MLX-4bit-mtp,
// through EngineScheduler. They fail until the EngineScheduler, AdapterStore and
// export stubs are implemented.

import Foundation
import MLX
import MLXLMCommon
import Testing
import ULINode

extension AcceptanceSuite {
    @Suite("Real model, EngineV2")
    struct RealModelV2 {
        /// What the node phase of A4 leaves behind: plain values, no model references.
        struct NodePhase {
            var promptTokens: [[Int]]
            var adapterTokens: [[Int]]   // index i: prompt i, X when even, Y when odd
            var baseTokens: [[Int]]      // prompts 0 to 9 on the base
            var stats: EngineStats
            var exportX: URL
            var exportY: URL
        }

        private func nodePhase(work: URL, xFile: URL) async throws -> NodePhase {
            let base = try await Real.load()
            let bank = try AdapterBank(base: base)
            let store = try V2.makeStore(base: base, bank: bank, work: work)
            try store.importFile(xFile, id: V2.adapterX, config: AdapterConfig())
            try V2.makeY(bank: bank, store: store, work: work)

            // Export while the node's model is loaded: the layout reads its module paths.
            let exportX = work.appendingPathComponent("export-x")
            let exportY = work.appendingPathComponent("export-y")
            try store.exportLoRAContainer(V2.adapterX, to: exportX)
            try store.exportLoRAContainer(V2.adapterY, to: exportY)

            let adapterRequests = Real.requests(base, maxTokens: 64).map { r -> InferenceRequest in
                var r = r
                r.adapter = r.id % 2 == 0 ? V2.adapterX : V2.adapterY
                return r
            }
            let baseRequests = Real.requests(base, maxTokens: 64).prefix(10).map { r -> InferenceRequest in
                var r = r
                r.id += 100
                return r
            }
            // The 20 adapter prompts and the 10 base prompts, interleaved.
            var ordered: [InferenceRequest] = []
            for i in 0 ..< adapterRequests.count {
                ordered.append(adapterRequests[i])
                if i < baseRequests.count { ordered.append(baseRequests[i]) }
            }
            let promptTokens = adapterRequests.map(\.promptTokens)

            return try await V2.withEngine(base: base, bank: bank, store: store) { scheduler in
                let out = try await V2.submitAll(scheduler, ordered)
                return NodePhase(
                    promptTokens: promptTokens,
                    adapterTokens: adapterRequests.map { out[$0.id] ?? [] },
                    baseTokens: baseRequests.map { out[$0.id] ?? [] },
                    stats: scheduler.stats, exportX: exportX, exportY: exportY)
            }
        }

        /// Fresh base, upstream LoRA loaded from the export, each prompt alone on an EngineV2.
        private func referencePhase(
            export: URL, prompts: [(index: Int, tokens: [Int])]
        ) async throws -> [Int: V2.ReferenceRun] {
            let base = try await Real.load()
            let container = try LoRAContainer.from(directory: export)
            try container.load(into: base.model)
            let engine = try V2.makeReferenceEngine(base: base)
            let requests = prompts.map {
                InferenceRequest(id: UInt64($0.index), promptTokens: $0.tokens, maxTokens: 64)
            }
            let runs: [UInt64: V2.ReferenceRun]
            do {
                runs = try await V2.runReference(engine: engine, requests)
            } catch {
                await engine.shutdown()
                throw error
            }
            await engine.shutdown()
            return Dictionary(uniqueKeysWithValues: runs.map { (Int($0.key), $0.value) })
        }

        @Test("A4_mixedAdapterBatchMatchesLoRAContainerReference")
        func a4() async throws {
            let xFile = V2.adapterXURL()
            guard FileManager.default.fileExists(atPath: xFile.path) else {
                Issue.record("A4 adapter X missing: \(xFile.path); set ULI_A4_ADAPTER_X")
                throw ModelMissing(path: xFile.path)
            }
            let work = try V2.makeWorkDirectory("a4")
            defer { try? FileManager.default.removeItem(at: work) }

            let node = try await nodePhase(work: work, xFile: xFile)
            // The node phase's base, bank, store and scheduler went out of scope with it.
            Memory.clearCache()
            let active = Memory.activeMemory
            #expect(active < 1_000_000_000, "MLX active memory is \(active) B before the reference phase")

            let evens = (0 ..< 20).filter { $0 % 2 == 0 }.map { (index: $0, tokens: node.promptTokens[$0]) }
            let odds = (0 ..< 20).filter { $0 % 2 == 1 }.map { (index: $0, tokens: node.promptTokens[$0]) }
            let referenceX = try await referencePhase(export: node.exportX, prompts: evens)
            Memory.clearCache()
            let referenceY = try await referencePhase(export: node.exportY, prompts: odds)
            let reference = referenceX.merging(referenceY) { a, _ in a }

            for i in 0 ..< 20 {
                let name = i % 2 == 0 ? "X" : "Y"
                let got = Array(node.adapterTokens[i].prefix(64))
                let want = Array((reference[i]?.tokens ?? []).prefix(64))
                #expect(want.count == 64, "prompt \(i) (\(name)): reference produced \(want.count) tokens")
                if let d = V2.firstDifference(got, want) {
                    let gap = d < (reference[i]?.steps.count ?? 0)
                        ? reference[i]?.steps[d].gap.map { String(format: "%.5f", $0) } ?? "n/a" : "n/a"
                    Issue.record(
                        """
                        prompt \(i) (\(name)): first difference at position \(d): node \
                        \(d < got.count ? String(got[d]) : "end") vs reference \
                        \(d < want.count ? String(want[d]) : "end"); reference top-2 gap \(gap); \
                        node top-2 gap n/a (InferenceRequest has no topLogprobs)
                        """)
                }
            }

            #expect(
                node.stats.maxDistinctAdaptersInForward >= 2,
                "no forward held two adapters (max \(node.stats.maxDistinctAdaptersInForward))")

            // Each adapter changes at least one prompt against the base run of the same prompt.
            let xChanged = stride(from: 0, to: 10, by: 2).contains {
                V2.firstDifference(node.adapterTokens[$0], node.baseTokens[$0]) != nil
            }
            let yChanged = stride(from: 1, to: 10, by: 2).contains {
                V2.firstDifference(node.adapterTokens[$0], node.baseTokens[$0]) != nil
            }
            #expect(xChanged, "adapter X left every prompt 0 to 8 (even) identical to base")
            #expect(yChanged, "adapter Y left every prompt 1 to 9 (odd) identical to base")
        }

        @Test("A5v2_first64TokensIdenticalWithTrainerAttachedOnEngineScheduler")
        func a5v2() async throws {
            let base = try await Real.load()
            let bank = try AdapterBank(base: base)
            let requests = Real.requests(base, maxTokens: 64)
            try #require(requests.count == 20)

            let baseline = try await V2.withEngine(base: base, bank: bank, store: nil) { s in
                var out: [[Int]] = []
                for r in requests { out.append(try await s.submit(r).value().tokens) }
                return out
            }

            let id = AdapterID("a5")
            try bank.create(id, config: AdapterConfig(), seed: 1)
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Real.trainingExamples,
                config: TrainingConfig(maxTokens: 64, accumulation: 2, epochs: 1000))
            let withTrainer = try await V2.withEngine(base: base, bank: bank, store: nil) { s in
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

        @Test("A5b_baseRowsUnaffectedByAdapterRowsInTheSameBatch")
        func a5b() async throws {
            let work = try V2.makeWorkDirectory("a5b")
            defer { try? FileManager.default.removeItem(at: work) }
            let base = try await Real.load()
            let bank = try AdapterBank(base: base)
            let store = try V2.makeStore(base: base, bank: bank, work: work)
            try V2.makeY(bank: bank, store: store, work: work)
            let requests = Array(Real.requests(base, maxTokens: 64).prefix(8))

            let (allBase, mixed) = try await V2.withEngine(base: base, bank: bank, store: store) { s in
                let first = try await V2.submitAll(s, requests)
                // Fresh ids: the first run's ids are finished, the second run reuses none live.
                let second = try await V2.submitAll(
                    s,
                    requests.map { r -> InferenceRequest in
                        var r = r
                        r.id += 100
                        if r.id % 2 == 1 { r.adapter = V2.adapterY }
                        return r
                    })
                return (first, second)
            }

            for i in [0, 2, 4, 6] {
                let a = allBase[UInt64(i)] ?? []
                let b = mixed[UInt64(i + 100)] ?? []
                #expect(a.count == 64, "prompt \(i): all-base run length \(a.count)")
                #expect(
                    Array(a.prefix(64)) == Array(b.prefix(64)),
                    "base prompt \(i) changed when odd rows named Y; first difference at \(V2.firstDifference(a, b).map(String.init) ?? "none")"
                )
            }
        }

        @Test("A3v2_trainerAddsAtMostOneGBPeakAndNoCopyOfTheBaseOnEngineScheduler")
        func a3v2() async throws {
            let base = try await Real.load()
            let bank = try AdapterBank(base: base)
            let requests = Real.requests(base, maxTokens: 64).prefix(4)

            // Serving only.
            Memory.clearCache()
            GPU.resetPeakMemory()
            try await V2.withEngine(base: base, bank: bank, store: nil) { s in
                for r in requests { _ = try await s.submit(r).value() }
            }
            Memory.clearCache()
            let servingActive = Memory.activeMemory
            let servingPeak = Memory.peakMemory

            // Serving plus an attached trainer, past its first optimizer update.
            let id = AdapterID("a3")
            try bank.create(id, config: AdapterConfig(), seed: 1)
            let adapterBytes = try bank.parameters(of: id).values.reduce(0) { $0 + $1.nbytes }
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Real.trainingExamples,
                config: TrainingConfig(accumulation: 2, epochs: 1000))
            Memory.clearCache()
            let attachedActive = Memory.activeMemory
            GPU.resetPeakMemory()
            try await V2.withEngine(base: base, bank: bank, store: nil) { s in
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
    }
}
