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

        /// The removal seam, called directly. A rejected id never reaches it with a hostile path
        /// (the job directory is swapped for ".rejected" first), so this test is what proves the
        /// direct-child check itself: every path below must survive except the one direct child.
        @Test("JG2_removeDirectChildDeletesOnlyDirectChildren")
        func jg2RemoveDirectChild() throws {
            let fm = FileManager.default
            let root = fm.temporaryDirectory.appendingPathComponent(
                "uli-jg2-\(UUID().uuidString.lowercased())", isDirectory: true)
            let jobs = root.appendingPathComponent("jobs", isDirectory: true)
            try fm.createDirectory(at: jobs, withIntermediateDirectories: true)
            defer { try? fm.removeItem(at: root) }

            func plantFile(_ url: URL) throws {
                try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try Data("keep".utf8).write(to: url)
            }
            func present(_ url: URL) -> Bool { fm.fileExists(atPath: url.path) }

            // Planted next to and inside the jobs folder. J is `jobs`, R is `root`.
            let jobsFile = jobs.appendingPathComponent("keep.txt")
            let rootFile = root.appendingPathComponent("sentinel.txt")
            let siblingJobFile = jobs.appendingPathComponent("j-99999999/sentinel.txt")
            let nestedFile = jobs.appendingPathComponent("a/b")
            let besideJobsFile = root.appendingPathComponent("x/sentinel.txt")
            let besideJobsFolder = root.appendingPathComponent("x", isDirectory: true)
            let removable = jobs.appendingPathComponent("j-0123abcd", isDirectory: true)
            let removableFile = removable.appendingPathComponent("rows.jsonl")
            for file in [jobsFile, rootFile, siblingJobFile, nestedFile, besideJobsFile, removableFile] {
                try plantFile(file)
            }

            // Paths are built as strings so that ".." survives until the seam standardizes it.
            func url(_ path: String) -> URL { URL(fileURLWithPath: path) }

            // Case "J itself": J and everything in it survive.
            JobRunner.removeDirectChild(jobs, in: jobs)
            #expect(present(jobs), "case 'J itself': the jobs folder was deleted")
            #expect(present(jobsFile), "case 'J itself': a file inside the jobs folder was deleted")
            #expect(present(siblingJobFile), "case 'J itself': a job inside the jobs folder was deleted")
            #expect(present(rootFile), "case 'J itself': a file beside the jobs folder was deleted")

            // Case "J/..": resolves to R, so R and its contents survive.
            JobRunner.removeDirectChild(url(jobs.path + "/.."), in: jobs)
            #expect(present(root), "case 'J/..': the parent of the jobs folder was deleted")
            #expect(present(rootFile), "case 'J/..': a file in the parent of the jobs folder was deleted")
            #expect(present(jobs), "case 'J/..': the jobs folder was deleted")
            #expect(present(besideJobsFile), "case 'J/..': a folder beside the jobs folder was deleted")

            // Case "J/j-99999999/..": resolves to J, so J and the job inside it survive.
            JobRunner.removeDirectChild(url(jobs.path + "/j-99999999/.."), in: jobs)
            #expect(present(jobs), "case 'J/j-99999999/..': the jobs folder was deleted")
            #expect(present(siblingJobFile), "case 'J/j-99999999/..': the job folder was deleted")
            #expect(present(jobsFile), "case 'J/j-99999999/..': a file inside the jobs folder was deleted")

            // Case "J/a/b": a file inside the folder J/a is not a direct child of J.
            JobRunner.removeDirectChild(nestedFile, in: jobs)
            #expect(present(nestedFile), "case 'J/a/b': a grandchild of the jobs folder was deleted")

            // Case "J/../x": resolves to R/x, a sibling of J.
            JobRunner.removeDirectChild(url(jobs.path + "/../x"), in: jobs)
            #expect(present(besideJobsFolder), "case 'J/../x': the folder beside the jobs folder was deleted")
            #expect(present(besideJobsFile), "case 'J/../x': a file in the folder beside the jobs folder was deleted")

            // Case "J/j-0123abcd": a direct child with a file inside is removed.
            JobRunner.removeDirectChild(removable, in: jobs)
            #expect(!present(removable), "case 'J/j-0123abcd': the direct child folder was not removed")
            #expect(!present(removableFile), "case 'J/j-0123abcd': a file inside the direct child was not removed")
            #expect(present(jobs), "case 'J/j-0123abcd': the jobs folder was deleted")
            #expect(present(siblingJobFile), "case 'J/j-0123abcd': another job folder was deleted")
            #expect(present(jobsFile), "case 'J/j-0123abcd': a file beside the removed job was deleted")
        }
    }
}
