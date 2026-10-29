// Acceptance test A10 and design 0005 section 10.6, NL1 to NL8: the job lifecycle on the node
// against an in-memory hub.

import Foundation
import MLX
import Testing

@testable import ULINode

extension HubSuite {
    @Suite("HubJob", .serialized)
    struct HubJobTests {
        /// The job directory is gone and no file under the node root holds the dataset.
        private func expectNoDataLeft(_ rig: HubRig, marker: String) {
            #expect(!HubData.exists(rig.jobDirectory), "job directory still exists")
            let leaks = HubData.filesContaining(marker, under: rig.root)
            #expect(leaks.isEmpty, "marker found in \(leaks.map(\.path))")
        }

        private func lastBeat(_ rig: HubRig) throws -> HubNodeJob {
            try #require(rig.hub.delivered.last?.job)
        }

        @Test("NL1_succeedingJobDeletesDataAndStoresAdapter")
        func nl1() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                rig.hub.assignment = HubData.assignment(dataset: dataset)
                let directoryModes = HubBox<[Int?]>([])
                let datasetModes = HubBox<[Int?]>([])
                rig.hub.onHeartbeat = { [jobs = rig.jobs] beat, _ in
                    guard let job = beat.job, job.phase == "training" else { return }
                    let directory = jobs.appendingPathComponent(job.id, isDirectory: true)
                    directoryModes.update { $0.append(HubData.mode(of: directory)) }
                    datasetModes.update {
                        $0.append(HubData.mode(of: directory.appendingPathComponent("dataset.jsonl")))
                    }
                }

                await rig.drive { rig.hub.acked }

                #expect(rig.hub.acked, "the outcome was never acknowledged")
                #expect(!directoryModes.value.isEmpty, "no heartbeat reported the training phase")
                #expect(directoryModes.value.allSatisfy { $0 == 0o700 })
                #expect(datasetModes.value.allSatisfy { $0 == 0o600 })
                expectNoDataLeft(rig, marker: marker)

                #expect(rig.hub.checkpointUploads.contains { $0.updates >= 2 })
                let upload = try #require(rig.hub.adapterUploads.first)
                #expect(rig.hub.adapterUploads.count == 1)
                #expect(upload.job == HubData.jobID)
                #expect(upload.sha256 == (try HubData.sha256(of: rig.storedAdapterFile)))
                #expect(upload.sha256 == HubData.sha256(upload.bytes))

                let last = try lastBeat(rig)
                #expect(last.outcome == "succeeded")
                #expect(last.dataDeleted)
                #expect(rig.runner.phase == "idle")

                let sidecar = rig.storedAdapterFile.deletingLastPathComponent()
                    .appendingPathComponent("adapter.json")
                let json = try #require(
                    try JSONSerialization.jsonObject(with: Data(contentsOf: sidecar)) as? [String: Any])
                #expect(json["origin"] as? String == "local")
                #expect(rig.store.storedIDs == [AdapterID(HubData.jobName)])
                #expect(rig.bank.adapterIDs.isEmpty)
            }
        }

        @Test("NL2_datasetShaMismatchFailsTheJob")
        func nl2() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let dataset = HubData.rows(marker: marker)
                var tampered = dataset
                let at = try #require(dataset.range(of: Data("q0".utf8))).lowerBound
                tampered[at + 1] = UInt8(ascii: "9")
                #expect(tampered.count == dataset.count && tampered != dataset)
                rig.hub.datasetBytes = tampered
                rig.hub.assignment = HubData.assignment(dataset: dataset)

                await rig.drive { rig.hub.acked }

                #expect(rig.hub.acked)
                let last = try lastBeat(rig)
                #expect(last.outcome == "failed")
                #expect(last.error.contains("sha256"), "error was: \(last.error)")
                #expect(last.dataDeleted)
                #expect(rig.hub.adapterUploads.isEmpty)
                #expect(rig.bank.adapterIDs.isEmpty)
                expectNoDataLeft(rig, marker: marker)
            }
        }

        @Test("NL3_badRowFailsTheJobNamingTheLine")
        func nl3() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let dataset = HubData.rows(marker: marker, badRow: 4)
                rig.hub.datasetBytes = dataset
                rig.hub.assignment = HubData.assignment(dataset: dataset)

                await rig.drive { rig.hub.acked }

                #expect(rig.hub.acked)
                let last = try lastBeat(rig)
                #expect(last.outcome == "failed")
                #expect(last.error.contains("line 5"), "error was: \(last.error)")
                #expect(last.dataDeleted)
                #expect(rig.hub.adapterUploads.isEmpty)
                #expect(rig.bank.adapterIDs.isEmpty)
                expectNoDataLeft(rig, marker: marker)
            }
        }

        @Test("NL4_cancelDeletesDataAndStoresNothing")
        func nl4() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                rig.hub.assignment = HubData.assignment(dataset: dataset)
                rig.hub.cancelAtMicroSteps = 2
                let captured = HubBox<Trainer?>(nil)

                await rig.drive(
                    onTick: {
                        if captured.value == nil { captured.value = rig.attachedTrainer() }
                    },
                    until: { rig.hub.acked })

                #expect(rig.hub.acked)
                let last = try lastBeat(rig)
                #expect(last.outcome == "cancelled")
                #expect(last.dataDeleted)
                #expect(last.microSteps >= 2)
                #expect(rig.hub.adapterUploads.isEmpty)
                #expect(!rig.store.storedIDs.contains(AdapterID(HubData.jobName)))
                #expect(rig.bank.adapterIDs.isEmpty)
                let trainer = try #require(captured.value, "the job's trainer was never attached")
                #expect(rig.scheduler.jobEnd(of: trainer) != nil)
                expectNoDataLeft(rig, marker: marker)
            }
        }

        @Test("NL5_runClearsLeftoverJobsBeforeTheFirstHeartbeat")
        func nl5() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let leftover = rig.jobs.appendingPathComponent("j-old", isDirectory: true)
                try FileManager.default.createDirectory(at: leftover, withIntermediateDirectories: true)
                try Data("{\"messages\": \"\(marker)\"}\n".utf8)
                    .write(to: leftover.appendingPathComponent("dataset.jsonl"))
                #expect(!HubData.filesContaining(marker, under: rig.jobs).isEmpty)

                let leftAtFirstBeat = HubBox<[String]?>(nil)
                rig.hub.onHeartbeat = { [jobs = rig.jobs] _, attempt in
                    if attempt == 0 {
                        leftAtFirstBeat.value =
                            (try? FileManager.default.contentsOfDirectory(atPath: jobs.path)) ?? ["unreadable"]
                    }
                }

                let task = Task { await rig.runner.run() }
                let reached = await HubTiny.waitUntil { !rig.hub.attempts.isEmpty }
                task.cancel()
                await task.value

                #expect(reached, "run() never sent a heartbeat")
                #expect(leftAtFirstBeat.value == [], "entries at the first heartbeat: \(String(describing: leftAtFirstBeat.value))")
                #expect(HubData.filesContaining(marker, under: rig.root).isEmpty)
            }
        }

        @Test("NL6_resumeFromCheckpointEqualsUninterruptedRun")
        func nl6() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let id = AdapterID(HubData.jobName)
                let examples = try HubData.examples(marker: marker, tokenizer: rig.base.tokenizer)
                let training = HubData.config.trainingConfig
                let adapterConfig = HubData.config.adapterConfig
                let seed = HubData.config.seed

                try rig.bank.create(id, config: adapterConfig, seed: seed)
                let reference = try Trainer(
                    base: rig.base, bank: rig.bank, adapter: id, examples: examples, config: training)
                for _ in 0 ..< 8 { _ = try reference.microStep() }
                let referenceFile = rig.root.appendingPathComponent("reference.safetensors")
                try rig.bank.save(id, to: referenceFile)
                try rig.bank.remove(id)

                try rig.bank.create(id, config: adapterConfig, seed: seed)
                let earlier = try Trainer(
                    base: rig.base, bank: rig.bank, adapter: id, examples: examples, config: training)
                for _ in 0 ..< 4 { _ = try earlier.microStep() }
                let checkpointFile = rig.root.appendingPathComponent("earlier.safetensors")
                try earlier.checkpoint(job: HubData.jobID).write(to: checkpointFile)
                try rig.bank.remove(id)
                let checkpointBytes = try Data(contentsOf: checkpointFile)
                try FileManager.default.removeItem(at: checkpointFile)

                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                rig.hub.checkpointBytes = checkpointBytes
                rig.hub.assignment = HubData.assignment(
                    dataset: dataset, checkpoint: (checkpointBytes, updates: 2, microSteps: 4))

                await rig.drive(fastTicks: 6, until: { rig.hub.acked })

                #expect(rig.hub.acked)
                let first = try #require(
                    rig.hub.delivered.compactMap(\.job).first { $0.phase == "training" })
                #expect(first.updates == 2)
                #expect(first.losses.from == 3)
                let last = try lastBeat(rig)
                #expect(last.outcome == "succeeded")
                #expect(last.updates == 4)
                #expect(last.microSteps == 8)

                let resumed = try loadArrays(url: rig.storedAdapterFile)
                let expected = try loadArrays(url: referenceFile)
                #expect(Set(resumed.keys) == Set(expected.keys) && !expected.isEmpty)
                for (key, value) in expected {
                    let got = try #require(resumed[key], "missing \(key)")
                    #expect(HubTiny.same(got, value), "\(key) differs from the uninterrupted run")
                }
            }
        }

        @Test("NL7_heartbeatOutageKeepsTrainingAndOutcome")
        func nl7() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                rig.hub.assignment = HubData.assignment(dataset: dataset)
                let outage = HubBox<(thrown: Int, before: Int, after: Int)>((0, 0, 0))
                let endedThrown = HubBox<Int>(0)
                rig.hub.onHeartbeat = { [scheduler = rig.scheduler] beat, _ in
                    let reports = scheduler.microStepReports.count
                    if let job = beat.job, job.phase == "ended" {
                        if endedThrown.value < 2 {
                            endedThrown.update { $0 += 1 }
                            throw FakeHubError(description: "hub unreachable")
                        }
                        return
                    }
                    var state = outage.value
                    if state.thrown == 0 {
                        guard let job = beat.job, job.phase == "training", job.microSteps >= 2
                        else { return }
                        state.before = reports
                    }
                    guard state.thrown < 3 else { return }
                    state.thrown += 1
                    if state.thrown == 3 { state.after = reports }
                    outage.value = state
                    throw FakeHubError(description: "hub unreachable")
                }

                await rig.drive(pauseMillis: 300, until: { rig.hub.acked })

                let state = outage.value
                #expect(state.thrown == 3, "the outage did not run")
                #expect(state.before < 8)
                #expect(state.after > state.before, "no micro-step ran during the outage")
                #expect(endedThrown.value == 2)
                let ended = rig.hub.attempts.compactMap(\.job).filter { $0.phase == "ended" }
                #expect(ended.count >= 3, "the outcome was not resent")
                #expect(rig.hub.acked)
                let last = try lastBeat(rig)
                #expect(last.outcome == "succeeded")
                #expect(rig.runner.phase == "idle")
                expectNoDataLeft(rig, marker: marker)
            }
        }

        @Test("NL8_trainingHeartbeatCarriesIdentityLoadAndMeanLosses")
        func nl8() async throws {
            let marker = HubData.newMarker()
            try await HubRig.with { rig in
                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                rig.hub.assignment = HubData.assignment(dataset: dataset)

                await rig.drive { rig.hub.acked }

                #expect(rig.hub.acked)
                let training = rig.hub.delivered.filter { $0.job?.phase == "training" }
                #expect(!training.isEmpty, "no heartbeat reported the training phase")
                let reports = rig.scheduler.microStepReports.map { Double($0.loss) }
                let accumulation = HubData.config.accumulation
                var checkedValues = 0
                for beat in training {
                    #expect(beat.node == rig.identity.node)
                    #expect(beat.instance == rig.identity.instance)
                    #expect(beat.url == rig.identity.url)
                    #expect(beat.base == "tiny")
                    #expect(beat.baseIdentity == HubTiny.identity)
                    #expect(beat.adapters.maxResident == 5)
                    #expect(beat.queueDepth >= 0)
                    #expect(beat.load.requestsPerMinute >= 0)
                    #expect(beat.load.trainingShare >= 0)
                    #expect(beat.load.longestPieceSeconds >= 0)
                    let job = try #require(beat.job)
                    #expect(job.id == HubData.jobID)
                    #expect(job.outcome == "")
                    #expect(!job.dataDeleted)
                    for (offset, value) in job.losses.values.enumerated() {
                        let update = job.losses.from + offset
                        try #require(update >= 1 && update * accumulation <= reports.count)
                        let slice = reports[(update - 1) * accumulation ..< update * accumulation]
                        let mean = slice.reduce(0, +) / Double(accumulation)
                        #expect(abs(value - mean) <= 1e-5 * max(1, abs(mean)), "update \(update): \(value) vs \(mean)")
                        checkedValues += 1
                    }
                }
                #expect(checkedValues > 0, "no heartbeat carried a loss")
            }
        }
    }
}
