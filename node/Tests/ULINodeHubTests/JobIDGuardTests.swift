// Design 0007, JG1 and JG2: the node checks a job id before it builds any path, and the
// failure path removes only a direct child of the jobs folder.

import Foundation
import MLX
import Testing

@testable import ULINode

extension HubSuite {
    @Suite("JobIDGuard", .serialized)
    struct JobIDGuardTests {
        static let badIDs = ["..", ".", "", "a/b", "../x", "J-0000000A", String(repeating: "a", count: 200)]

        /// Files and folders that must survive a rejected assignment, keyed for the message.
        private struct Sentinels {
            var files: [String: URL] = [:]
            var folders: [String: URL] = [:]
        }

        private func plant(_ rig: HubRig) throws -> Sentinels {
            let fm = FileManager.default
            var s = Sentinels()
            func file(_ key: String, _ url: URL) throws {
                try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data("keep".utf8).write(to: url)
                s.files[key] = url
            }
            try file("parent of jobs", rig.root.appendingPathComponent("sentinel.txt"))
            try file("beside jobs", rig.adapters.appendingPathComponent("sentinel.txt"))
            try file("parent/x", rig.root.appendingPathComponent("x/sentinel.txt"))
            try file("sibling job", rig.jobs.appendingPathComponent("j-99999999/sentinel.txt"))
            s.folders["jobs folder"] = rig.jobs
            return s
        }

        private func expectSurvives(_ s: Sentinels, id: String) {
            for (key, url) in s.files.sorted(by: { $0.key < $1.key }) {
                #expect(HubData.exists(url), "id '\(id)': sentinel \(key) was deleted")
            }
            for (key, url) in s.folders.sorted(by: { $0.key < $1.key }) {
                #expect(HubData.exists(url), "id '\(id)': \(key) was deleted")
            }
        }

        private func reject(_ id: String) async throws {
            try await HubRig.with { rig in
                let marker = HubData.newMarker()
                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                var assignment = HubData.assignment(dataset: dataset)
                assignment.id = id
                rig.hub.assignment = assignment
                let sentinels = try plant(rig)

                await rig.drive(ticks: 40) { rig.hub.acked }

                #expect(rig.hub.acked, "id '\(id)': the outcome was never reported")
                let last = try #require(rig.hub.delivered.last?.job)
                #expect(last.outcome == "failed", "id '\(id)': outcome was \(last.outcome)")
                #expect(rig.hub.downloads.isEmpty, "id '\(id)': the node fetched a file before refusing the id")
                #expect(rig.hub.adapterUploads.isEmpty)
                expectSurvives(sentinels, id: id)
            }
        }

        @Test("JG1_badJobIDFailsTheJobAndDeletesNothingOutsideIt", arguments: JobIDGuardTests.badIDs)
        func jg1(id: String) async throws {
            try await reject(id)
        }

        @Test("JG1_validIDIsStillAccepted")
        func jg1Valid() async throws {
            try await HubRig.with { rig in
                let marker = HubData.newMarker()
                let dataset = HubData.rows(marker: marker)
                rig.hub.datasetBytes = dataset
                var assignment = HubData.assignment(dataset: dataset)
                assignment.id = "j-0123abcd"
                rig.hub.assignment = assignment

                await rig.drive { rig.hub.acked }

                #expect(rig.hub.acked)
                #expect(rig.hub.downloads.first?.job == "j-0123abcd", "prepare did not proceed")
                let last = try #require(rig.hub.delivered.last?.job)
                #expect(last.outcome == "succeeded", "outcome \(last.outcome): \(last.error)")
            }
        }

        /// end() removes a direct child of the jobs folder and nothing else, whatever the id
        /// is: the jobs folder itself and a sibling job survive an id that resolves to them.
        @Test(
            "JG2_endRemovesOnlyADirectChildOfTheJobsFolder",
            arguments: ["", ".", "..", "../x", "j-99999999/.."])
        func jg2(id: String) async throws {
            try await reject(id)
        }
    }
}
