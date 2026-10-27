// Fast tests for ULIMeasure (no model, no network): docs/design/0002-measurement-and-evidence.md.

import CryptoKit
import Foundation
import Testing

@testable import ULIMeasure

private func tempDir() throws -> URL {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("uli-measure-\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

private func sha256Hex(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private func machine() -> MachineInfo {
    MachineInfo(
        chip: "Apple M4 Pro", gpuCores: 16, ramBytes: 16 << 30, macOSVersion: "26.2",
        powerSource: "AC Power", lowPowerMode: false, thermalState: "nominal")
}

private func source() -> SourceInfo {
    SourceInfo(
        gitCommit: "abc123", gitDirty: false, patchHashes: ["0001-x.patch": "ff"],
        vendorPins: ["MLX_SWIFT_PIN": "eedca444"])
}

private func model() -> ModelInfo {
    ModelInfo(directory: "/m", revision: "rev", weightHash: "deadbeef", weightFiles: ["a": "00"])
}

@Suite struct StatisticsTests {
    @Test func nearestRankPercentilesOnKnownInput() {
        // 1...100: nearest rank gives p50 = 50, p90 = 90, p99 = 99, max = 100.
        let s = Stats(values: (1...100).map(Double.init).shuffled())
        #expect(s.count == 100)
        #expect(s.p50 == 50)
        #expect(s.p90 == 90)
        #expect(s.p99 == 99)
        #expect(s.max == 100)
    }

    @Test func smallSampleUsesCeilingRank() {
        let s = Stats(values: [10, 20, 30, 40])
        #expect(s.p50 == 20)  // ceil(0.5 * 4) = rank 2
        #expect(s.p90 == 40)  // ceil(3.6) = rank 4
        #expect(s.p99 == 40)
    }

    @Test func singleAndEmpty() {
        let one = Stats(values: [7])
        #expect(one.p50 == 7 && one.p99 == 7 && one.max == 7 && one.count == 1)
        let none = Stats(values: [])
        #expect(none.count == 0)
        #expect(none.p50 == nil && none.p99 == nil && none.max == nil)
    }
}

@Suite struct ScheduleTests {
    @Test func sameSeedSameSchedule() {
        let a = PoissonSchedule.arrivals(ratePerSecond: 0.5, durationSeconds: 600, seed: 42)
        let b = PoissonSchedule.arrivals(ratePerSecond: 0.5, durationSeconds: 600, seed: 42)
        let c = PoissonSchedule.arrivals(ratePerSecond: 0.5, durationSeconds: 600, seed: 43)
        #expect(a == b)
        #expect(a != c)
    }

    @Test func increasingAndWithinDuration() {
        let a = PoissonSchedule.arrivals(ratePerSecond: 0.5, durationSeconds: 600, seed: 1)
        #expect(zip(a, a.dropFirst()).allSatisfy { $0 < $1 })
        #expect(a.allSatisfy { $0 >= 0 && $0 < 600 })
    }

    @Test func meanRateMatches() {
        // 20 hours at 0.5/s: expect 36,000 arrivals, sd 190; allow 4 sd.
        let a = PoissonSchedule.arrivals(ratePerSecond: 0.5, durationSeconds: 72_000, seed: 7)
        #expect(abs(Double(a.count) - 36_000) < 760)
        let gaps = zip(a, a.dropFirst()).map { $1 - $0 }
        let mean = gaps.reduce(0, +) / Double(gaps.count)
        #expect(abs(mean - 2.0) < 0.05)
    }
}

@Suite struct VerdictTests {
    @Test func atMostCarriesValueThresholdAndResult() {
        let ok = Verdict.atMost("ttft_p99", value: 1.0, threshold: 1.0)
        #expect(ok.pass && ok.value == 1.0 && ok.threshold == 1.0)
        let bad = Verdict.atMost("ttft_p99", value: 1.01, threshold: 1.0)
        #expect(!bad.pass)
    }

    @Test func atLeastAndMissingValue() {
        #expect(Verdict.atLeast("delta", value: 15, threshold: 15).pass)
        #expect(!Verdict.atLeast("delta", value: 14.9, threshold: 15).pass)
        let missing = Verdict.atLeast("delta", value: nil, threshold: 15)
        #expect(!missing.pass && missing.value == nil)
    }

    @Test func encodesValueThresholdPass() throws {
        let data = try JSONEncoder().encode(Verdict.atMost("x", value: 2, threshold: 3))
        let obj = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(obj["value"] as? Double == 2)
        #expect(obj["threshold"] as? Double == 3)
        #expect(obj["pass"] as? Bool == true)
    }
}

@Suite struct GzipTests {
    @Test func roundTripsThroughGunzip() throws {
        let dir = try tempDir()
        var text = ""
        for i in 0..<5000 { text += "{\"line\":\(i),\"pad\":\"\(String(repeating: "x", count: i % 50))\"}\n" }
        let original = Data(text.utf8)
        let gz = Gzip.compress(original)
        #expect(gz.count < original.count)
        let path = dir.appendingPathComponent("t.gz")
        try gz.write(to: path)
        let out = try run("/usr/bin/gunzip", ["-c", path.path])
        #expect(out == original)
    }

    @Test func emptyAndIncompressibleRoundTrip() throws {
        let dir = try tempDir()
        var random = SystemRandomNumberGenerator()
        let noise = Data((0..<200_000).map { _ in UInt8.random(in: 0...255, using: &random) })
        for (name, payload) in [("empty", Data()), ("noise", noise)] {
            let path = dir.appendingPathComponent("\(name).gz")
            try Gzip.compress(payload).write(to: path)
            #expect(try run("/usr/bin/gunzip", ["-c", path.path]) == payload)
        }
    }

    private func run(_ exe: String, _ args: [String]) throws -> Data {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: exe)
        p.arguments = args
        let pipe = Pipe()
        p.standardOutput = pipe
        try p.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        #expect(p.terminationStatus == 0)
        return data
    }
}

@Suite struct GapTests {
    @Test func findsGapsAboveOneSecond() {
        let times = [0, 0.5, 1.0, 2.6, 3.1, 4.0, 5.1]
        let gaps = SamplerGaps.find(times: times, threshold: 1.0)
        #expect(gaps.count == 2)
        #expect(gaps[0].start == 1.0 && gaps[0].end == 2.6)
        #expect(abs(gaps[1].length - 1.1) < 1e-9)
    }

    @Test func exactlyOneSecondIsNotAGap() {
        #expect(SamplerGaps.find(times: [0, 0.5, 1.5, 2.5], threshold: 1.0).isEmpty)
    }

    @Test func samplerRecordsAndStops() {
        let sampler = Sampler(intervalSeconds: 0.02) {
            Sample(
                tSeconds: 0, mlxActive: 1, mlxPeak: 2, mlxCache: 3, residentBytes: 4,
                thermalState: "nominal", powerSource: "AC Power")
        }
        sampler.start()
        Thread.sleep(forTimeInterval: 0.3)
        let result = sampler.stop()
        #expect(result.samples.count >= 5)
        #expect(zip(result.samples, result.samples.dropFirst()).allSatisfy { $0.tSeconds < $1.tSeconds })
        #expect(result.gaps.isEmpty)
    }
}

@Suite struct ValidityTests {
    private func ev(_ kind: String, _ id: UInt64? = nil, t: UInt64 = 0) -> Event {
        Event(tNanos: t, kind: kind, id: id)
    }

    @Test func completeEventsAreValid() {
        let events = [
            ev("request_submitted", 1), ev("first_token", 1), ev("request_finished", 1),
            ev("micro_step_start", 7), ev("micro_step_end", 7),
        ]
        #expect(Validity.missingEvents(events).isEmpty)
    }

    @Test func detectsMissingEvents() {
        let events = [
            ev("request_submitted", 1), ev("first_token", 1),  // no finish
            ev("request_submitted", 2), ev("request_finished", 2),  // no first token
            ev("micro_step_start", 9),  // no end
        ]
        let missing = Validity.missingEvents(events)
        #expect(missing.count == 3)
    }

    @Test func gapsOrMissingEventsMarkInvalid() {
        let clean = Validity.evaluate(samples: [], gaps: [], events: [])
        #expect(clean.valid)
        let gap = SamplerGap(start: 1, end: 3)
        #expect(!Validity.evaluate(samples: [], gaps: [gap], events: []).valid)
        let broken = Validity.evaluate(samples: [], gaps: [], events: [ev("request_submitted", 1)])
        #expect(!broken.valid && !broken.reasons.isEmpty)
    }
}

@Suite struct BundleTests {
    @Test func manifestHashesMatchFileContents() throws {
        let dir = try tempDir().appendingPathComponent("bundle")
        let meta = RunMetadata(
            run: "a1-learning", arguments: ["--seed", "0"], startedAt: Date(timeIntervalSince1970: 0),
            endedAt: Date(timeIntervalSince1970: 5), exitCode: 0, source: source(), model: model(),
            machineStart: machine(), machineEnd: machine())
        let events = [Event(tNanos: 1, kind: "request_submitted", id: 1)]
        let samples = [
            Sample(
                tSeconds: 0.5, mlxActive: 1, mlxPeak: 2, mlxCache: 3, residentBytes: 4,
                thermalState: "nominal", powerSource: "AC Power")
        ]
        let summary = Summary(
            run: "a1-learning", valid: true, invalidReasons: [], validity: ValidityReport(
                valid: true, reasons: [], samplerGaps: 0, maxGapSeconds: 0, missingEvents: []),
            verdicts: [Verdict.atLeast("delta", value: 20, threshold: 15)],
            results: ["accuracy": .number(0.9)])
        try EvidenceBundle.write(
            to: dir, metadata: meta, events: events, samples: samples, summary: summary)

        let names = try FileManager.default.contentsOfDirectory(atPath: dir.path).sorted()
        #expect(names == [
            "events.jsonl.gz", "manifest.json", "metadata.json", "samples.jsonl.gz", "summary.json",
        ])
        let manifest = try JSONDecoder().decode(
            Manifest.self, from: Data(contentsOf: dir.appendingPathComponent("manifest.json")))
        #expect(manifest.files.map(\.file).sorted() == names.filter { $0 != "manifest.json" })
        for entry in manifest.files {
            let data = try Data(contentsOf: dir.appendingPathComponent(entry.file))
            #expect(entry.sha256 == sha256Hex(data))
            #expect(entry.size == data.count)
        }
    }

    @Test func eventsAreOneJSONLinePerEvent() throws {
        let events = (0..<3).map { Event(tNanos: UInt64($0), kind: "first_token", id: UInt64($0)) }
        let lines = String(decoding: EvidenceBundle.jsonLines(events), as: UTF8.self)
            .split(separator: "\n")
        #expect(lines.count == 3)
        for line in lines { _ = try JSONSerialization.jsonObject(with: Data(line.utf8)) }
    }
}

@Suite struct PreflightTests {
    struct Boom: Error {}

    private func good() -> Probes {
        Probes(machine: { machine() }, source: { source() }, model: { _ in model() })
    }

    @Test func startsWhenEverythingIsRecordable() throws {
        let pre = try Preflight.begin(modelDirectory: URL(fileURLWithPath: "/m"), probes: good())
        #expect(pre.source.gitCommit == "abc123")
        #expect(pre.machine.chip == "Apple M4 Pro")
    }

    @Test func refusesWhenSourceCannotBeRecorded() {
        var p = good()
        p.source = { throw Boom() }
        #expect(throws: MeasureError.self) {
            try Preflight.begin(modelDirectory: URL(fileURLWithPath: "/m"), probes: p)
        }
    }

    @Test func refusesWhenModelCannotBeRecorded() {
        var p = good()
        p.model = { _ in throw Boom() }
        #expect(throws: MeasureError.self) {
            try Preflight.begin(modelDirectory: URL(fileURLWithPath: "/m"), probes: p)
        }
    }

    @Test func refusesWhenMachineCannotBeRecorded() {
        var p = good()
        p.machine = { throw Boom() }
        #expect(throws: MeasureError.self) {
            try Preflight.begin(modelDirectory: URL(fileURLWithPath: "/m"), probes: p)
        }
    }

    @Test func modelProbeRefusesAnEmptyDirectory() throws {
        let dir = try tempDir()
        #expect(throws: MeasureError.self) { try ModelProbe.probe(directory: dir) }
    }

    @Test func modelProbeHashesShardsNamedByTheIndex() throws {
        let dir = try tempDir()
        try Data("weights".utf8).write(to: dir.appendingPathComponent("a.safetensors"))
        let index = #"{"metadata":{},"weight_map":{"x":"a.safetensors","y":"a.safetensors"}}"#
        try Data(index.utf8).write(to: dir.appendingPathComponent("model.safetensors.index.json"))
        let info = try ModelProbe.probe(directory: dir)
        #expect(info.weightFiles["a.safetensors"] == sha256Hex(Data("weights".utf8)))
        #expect(info.weightFiles["model.safetensors.index.json"] == sha256Hex(Data(index.utf8)))
        #expect(!info.weightHash.isEmpty)
    }

    @Test func vendorPinsParseFromBootstrap() {
        let text = "set -e\nMLX_SWIFT_LM_PIN=aee6eb\n# MLX_X_PIN=no\nMLX_SWIFT_PIN=eedca4\nfoo=bar\n"
        #expect(SourceProbe.parsePins(text) == ["MLX_SWIFT_LM_PIN": "aee6eb", "MLX_SWIFT_PIN": "eedca4"])
    }

    @Test func realMachineProbeReadsThisMachine() throws {
        let m = try MachineProbe.probe()
        #expect(!m.chip.isEmpty)
        #expect(m.ramBytes > 0)
        #expect(!m.macOSVersion.isEmpty)
        #expect(["AC Power", "Battery Power"].contains(m.powerSource) || !m.powerSource.isEmpty)
    }

    @Test func realSourceProbeReadsThisRepository() throws {
        let root = try SourceProbe.findRepoRoot(from: URL(fileURLWithPath: #filePath))
        let info = try SourceProbe.probe(repoRoot: root)
        #expect(info.gitCommit.count == 40)
        #expect(info.patchHashes.keys.contains { $0.hasSuffix(".patch") })
        #expect(info.vendorPins["MLX_SWIFT_PIN"]?.count == 40)
    }
}

@Suite("PairedDifferences") struct PairedDifferencesTests {
    @Test func pairsByRequestIndexAndSkipsUnmatched() {
        let baseline: [Int: Double] = [0: 0.10, 1: 0.20, 3: 0.40]
        let candidate: [Int: Double] = [0: 0.15, 1: 0.20, 2: 9.0, 3: 0.50]
        let d = pairedDifferences(baseline: baseline, candidate: candidate)
        // Index 2 has no baseline partner; the rest are candidate minus baseline, by index order.
        #expect(d.count == 3)
        #expect(abs(d[0] - 0.05) < 1e-12)
        #expect(d[1] == 0)
        #expect(abs(d[2] - 0.10) < 1e-12)
    }
}
