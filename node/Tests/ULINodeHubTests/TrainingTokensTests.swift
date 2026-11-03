// Design 0009, D7, MX11 and MX12: the node keeps an exact running total of trained tokens, puts
// it in every checkpoint and every job report, and continues it after a resume.
//
// Expected per-step counts come from a reference Trainer run over the same examples the rig's
// job trains on (as NL6 does); the sum of its MicroStepReport.tokens is the oracle.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@testable import ULINode

extension HubSuite {
    @Suite("TrainingTokens", .serialized)
    struct TrainingTokensTests {
        /// The per-step token counts of the first `steps` micro-steps of the rig's job.
        private func stepTokens(_ rig: HubRig, marker: String, steps: Int) throws -> [Int] {
            let id = AdapterID("tokens-reference")
            let examples = try HubData.examples(marker: marker, tokenizer: rig.base.tokenizer)
            try rig.bank.create(id, config: HubData.config.adapterConfig, seed: HubData.config.seed)
            let reference = try Trainer(
                base: rig.base, bank: rig.bank, adapter: id, examples: examples,
                config: HubData.config.trainingConfig)
            var counts: [Int] = []
            for _ in 0 ..< steps { counts.append(try reference.microStep().tokens) }
            try rig.bank.remove(id)
            return counts
        }

        @Test("MX11_reportedTokensEqualTheSumOfMicroStepTokensAndCheckpointsCarryTheRunningTotal")
        func mx11() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                rig.hub.assignment = HubData.assignment(dataset: dataset)

                await rig.drive(fastTicks: 6, until: { rig.hub.acked })

                #expect(rig.hub.acked)
                let last = try #require(rig.hub.delivered.compactMap(\.job).last)
                #expect(last.outcome == "succeeded")
                #expect(last.microSteps == 8)
                let counts = try stepTokens(rig, marker: marker, steps: last.microSteps)
                #expect(counts.allSatisfy { $0 > 0 })
                #expect(last.tokens == counts.reduce(0, +), "reported \(last.tokens), steps sum to \(counts.reduce(0, +))")

                let adapterUpload = try #require(rig.hub.adapterUploads.first)
                #expect(
                    adapterUpload.tokens == counts.reduce(0, +),
                    "adapter upload carries \(adapterUpload.tokens), steps sum to \(counts.reduce(0, +))")

                let uploads = rig.hub.checkpointUploads
                #expect(!uploads.isEmpty, "no checkpoint was uploaded")
                for upload in uploads {
                    let file = rig.root.appendingPathComponent("mx11-\(upload.microSteps).safetensors")
                    try upload.bytes.write(to: file)
                    let checkpoint = try TrainerCheckpoint.read(from: file)
                    try FileManager.default.removeItem(at: file)
                    let expected = counts.prefix(upload.microSteps).reduce(0, +)
                    #expect(
                        checkpoint.tokens == expected,
                        "checkpoint at \(upload.microSteps) micro-steps holds \(checkpoint.tokens), expected \(expected)")
                }
            }
        }

        @Test("MX12_resumedJobContinuesTheTotalFromTheCheckpoint")
        func mx12() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let id = AdapterID(HubData.jobName)
                let examples = try HubData.examples(marker: marker, tokenizer: rig.base.tokenizer)
                let counts = try stepTokens(rig, marker: marker, steps: 8)
                let carried = 100_000

                try rig.bank.create(id, config: HubData.config.adapterConfig, seed: HubData.config.seed)
                let earlier = try Trainer(
                    base: rig.base, bank: rig.bank, adapter: id, examples: examples,
                    config: HubData.config.trainingConfig)
                for _ in 0 ..< 4 { _ = try earlier.microStep() }
                var checkpoint = try earlier.checkpoint(job: HubData.jobID)
                checkpoint.tokens = carried
                let file = rig.root.appendingPathComponent("earlier.safetensors")
                try checkpoint.write(to: file)
                try rig.bank.remove(id)
                let checkpointBytes = try Data(contentsOf: file)
                try FileManager.default.removeItem(at: file)

                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                rig.hub.checkpointBytes = checkpointBytes
                rig.hub.assignment = HubData.assignment(
                    dataset: dataset, checkpoint: (checkpointBytes, updates: 2, microSteps: 4))

                await rig.drive(fastTicks: 6, until: { rig.hub.acked })

                #expect(rig.hub.acked)
                let beats = rig.hub.delivered.compactMap(\.job)
                let first = try #require(beats.first { $0.phase == "training" })
                #expect(first.tokens >= carried, "first report holds \(first.tokens), below the checkpoint's \(carried)")
                let last = try #require(beats.last)
                #expect(last.outcome == "succeeded")
                #expect(last.tokens == carried + counts.suffix(4).reduce(0, +),
                    "reported \(last.tokens), expected \(carried + counts.suffix(4).reduce(0, +))")
            }
        }

        @Test("C1_checkpointWrittenAfterAResumeHoldsTheCarriedTotalPlusTheStepsSinceTheResume")
        func c1() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let id = AdapterID(HubData.jobName)
                let examples = try HubData.examples(marker: marker, tokenizer: rig.base.tokenizer)
                let counts = try stepTokens(rig, marker: marker, steps: 8)
                let carried = 100_000

                try rig.bank.create(id, config: HubData.config.adapterConfig, seed: HubData.config.seed)
                let earlier = try Trainer(
                    base: rig.base, bank: rig.bank, adapter: id, examples: examples,
                    config: HubData.config.trainingConfig)
                for _ in 0 ..< 4 { _ = try earlier.microStep() }
                var checkpoint = try earlier.checkpoint(job: HubData.jobID)
                checkpoint.tokens = carried
                let file = rig.root.appendingPathComponent("c1-earlier.safetensors")
                try checkpoint.write(to: file)
                try rig.bank.remove(id)
                let checkpointBytes = try Data(contentsOf: file)
                try FileManager.default.removeItem(at: file)

                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                rig.hub.checkpointBytes = checkpointBytes
                var assignment = HubData.assignment(
                    dataset: dataset, checkpoint: (checkpointBytes, updates: 2, microSteps: 4))
                assignment.config.checkpointEvery = 1
                rig.hub.assignment = assignment

                await rig.drive(fastTicks: 6, until: { rig.hub.acked })

                #expect(rig.hub.acked)
                let later = rig.hub.checkpointUploads.filter { $0.microSteps > 4 }
                #expect(!later.isEmpty, "no checkpoint was uploaded after the resume")
                for upload in later {
                    let out = rig.root.appendingPathComponent("c1-\(upload.microSteps).safetensors")
                    try upload.bytes.write(to: out)
                    let read = try TrainerCheckpoint.read(from: out)
                    try FileManager.default.removeItem(at: out)
                    let expected = carried + counts[4 ..< upload.microSteps].reduce(0, +)
                    #expect(
                        read.tokens == expected,
                        "checkpoint at \(upload.microSteps) micro-steps holds \(read.tokens), expected \(expected)")
                }
            }
        }

        @Test("MX14_standaloneNodeHeartbeatSaysUliNode")
        func mx14Standalone() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                rig.hub.assignment = HubData.assignment(dataset: dataset)
                await rig.drive(fastTicks: 2, until: { false })
                #expect(!rig.hub.delivered.isEmpty)
                #expect(rig.hub.delivered.allSatisfy { $0.kind == "uli-node" })
            }
        }

        @Test("MX14_hostedNodeHeartbeatSaysDarkbloomProvider")
        func mx14Hosted() async throws {
            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("uli-mx14-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            let hub = FakeHub()
            let bridge = HubBridge(hub: hub)
            defer { bridge.stop() }
            let hubURL = try await bridge.start()

            let base = try HubTiny.makeBase()
            let model = try #require(base.model as? Qwen35TextModel)
            let tokenizer = HubByteTokenizer()
            let options = HostedNode.Options(
                baseID: "tiny", advertisedURL: "http://127.0.0.1:8000",
                adaptersDirectory: root.appendingPathComponent("adapters"),
                jobsDirectory: root.appendingPathComponent("jobs"),
                hubURL: hubURL, apiKey: "secret")
            let node = try HostedNode(
                model: model, tokenizer: tokenizer, identity: HubTiny.identity, options: options)
            let caches = model.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) }
            let engine = EngineV2(
                model: CBv2SteppableLanguageModelAdapter(model),
                layerKinds: model.cbv2LayerKinds,
                backend: CBv2ContiguousKVBackend(
                    config: .init(bytesCapacity: 64 << 20, kvDType: .bfloat16)),
                cacheProvider: CBv2LayerCacheBank(caches: caches),
                sampler: CBv2GreedySampler(),
                detokenizerFactory: CBv2TextDetokenizerFactory(tokenizer: tokenizer),
                schedulerConfig: .init(
                    maxConcurrentRequests: 4, maxBatchedTokensPerStep: 2048,
                    prefillChunkSize: 16, maxWaiting: 64, enablePrefixCache: false),
                loopObserver: node.loopObserver)
            do {
                try node.engineStarted(engine)
                let beat = await HubTiny.waitUntil(timeout: 60) { !hub.delivered.isEmpty }
                await node.stop()
                await engine.shutdown()
                #expect(beat, "no heartbeat reached the hub")
            } catch {
                await node.stop()
                await engine.shutdown()
                throw error
            }
            #expect(!hub.delivered.isEmpty)
            #expect(hub.delivered.allSatisfy { $0.kind == "darkbloom-provider" })
        }
    }
}
