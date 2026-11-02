// Design 0009, D7, MX11 and MX12: the node keeps an exact running total of trained tokens, puts
// it in every checkpoint and every job report, and continues it after a resume.
//
// Expected per-step counts come from a reference Trainer run over the same examples the rig's
// job trains on (as NL6 does); the sum of its MicroStepReport.tokens is the oracle.

import Foundation
import MLX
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
    }
}
