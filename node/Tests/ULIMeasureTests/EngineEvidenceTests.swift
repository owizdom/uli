// Tests for the EngineV2 evidence fields of design 0004 section 8.2 and the A1e comparison of
// section 8.1 (no model, no network).

import Foundation
import Testing

@testable import ULIMeasure

private let second: UInt64 = 1_000_000_000

private func counters(
    idle: Int = 0, pieces: Int = 0, untargeted: Int = 0, packed: Int = 0, skips: [String: Int] = [:]
) -> EngineCounters {
    EngineCounters(
        idleCalls: idle, piecesRun: pieces, untargetedForwards: untargeted, packedPrefillGroups: packed,
        skips: skips)
}

@Suite struct IdleFractionTests {
    @Test func noRequestsMeansTheWholeWindowIsIdle() {
        #expect(IdleFraction.compute(intervals: [], windowStart: 0, windowEnd: 10 * second) == 1)
    }

    @Test func overlappingRequestsCountOnce() {
        // Busy 2..6 s (two overlapping requests) and 8..9 s: 5 s busy of 10.
        let iv: [(start: UInt64, end: UInt64)] = [
            (2 * second, 5 * second), (3 * second, 6 * second), (8 * second, 9 * second),
        ]
        #expect(IdleFraction.compute(intervals: iv, windowStart: 0, windowEnd: 10 * second) == 0.5)
    }

    @Test func intervalsAreClippedToTheWindow() {
        let iv: [(start: UInt64, end: UInt64)] = [(0, 3 * second), (9 * second, 20 * second)]
        // Window 2..10 s: busy 2..3 and 9..10 = 2 s of 8.
        #expect(IdleFraction.compute(intervals: iv, windowStart: 2 * second, windowEnd: 10 * second) == 0.75)
    }

    @Test func anEmptyWindowIsNotIdle() {
        #expect(IdleFraction.compute(intervals: [], windowStart: 5, windowEnd: 5) == 0)
    }
}

@Suite struct EngineArmSummaryTests {
    @Test func countersAreDeltasOverTheArm() {
        let start = counters(idle: 10, pieces: 4, skips: ["pressure": 1, "swapping": 0])
        let end = counters(idle: 25, pieces: 9, untargeted: 0, packed: 0, skips: ["pressure": 4, "swapping": 0])
        let s = EngineArmSummary.between(start: start, end: end, idleFraction: 0.25)
        #expect(s.idleCalls == 15)
        #expect(s.piecesRun == 5)
        #expect(s.skipsByReason == ["pressure": 3, "swapping": 0])
        #expect(s.idleFraction == 0.25)
    }

    @Test func untargetedAndPackedAreReportedAsTheCumulativeValueAtTheArmEnd() {
        let s = EngineArmSummary.between(
            start: counters(untargeted: 1, packed: 2), end: counters(untargeted: 3, packed: 2), idleFraction: 0)
        #expect(s.untargetedForwardCount == 3)
        #expect(s.packedPrefillGroups == 2)
    }

    @Test func jsonCarriesTheNamedFields() {
        let s = EngineArmSummary.between(
            start: counters(), end: counters(idle: 2, pieces: 1, skips: ["pressure": 1]), idleFraction: 0.5)
        guard case .object(let o) = s.json else { Issue.record("not an object"); return }
        #expect(o["idle_calls"] == .int(2))
        #expect(o["pieces_run"] == .int(1))
        #expect(o["skips_by_reason"] == .object(["pressure": .int(1)]))
        #expect(o["idle_fraction"] == .number(0.5))
        #expect(o["untargeted_forward_count"] == .int(0))
        #expect(o["packed_prefill_groups"] == .int(0))
    }
}

@Suite struct EngineValidityTests {
    @Test func anyUntargetedForwardInvalidatesTheRun() {
        let v = Validity.evaluate(samples: [], gaps: [], events: [], engine: counters(untargeted: 1))
        #expect(!v.valid)
        #expect(v.reasons.contains { $0.contains("untargeted") })
    }

    @Test func anyPackedPrefillGroupInvalidatesTheRun() {
        let v = Validity.evaluate(samples: [], gaps: [], events: [], engine: counters(packed: 1))
        #expect(!v.valid)
        #expect(v.reasons.contains { $0.contains("packed prefill") })
    }

    @Test func cleanEngineCountersAndNoEngineKeepTheRunValid() {
        #expect(Validity.evaluate(samples: [], gaps: [], events: [], engine: counters()).valid)
        #expect(Validity.evaluate(samples: [], gaps: [], events: []).valid)
    }
}

@Suite struct EngineEventDeriverTests {
    @Test func gateSkipFiresOnceForARunOfTheSameReason() {
        var d = EngineEventDeriver()
        var events: [Event] = []
        events += d.observe(at: 1 * second, counters(idle: 1, skips: ["pressure": 1]))
        events += d.observe(at: 1 * second + 100, counters(idle: 2, skips: ["pressure": 2]))
        events += d.observe(at: 1 * second + 200, counters(idle: 3, skips: ["pressure": 3]))
        let skips = events.filter { $0.kind == "gate_skip" }
        #expect(skips.count == 1)
        #expect(skips[0].reason == "pressure")
        #expect(skips[0].values?["skips_total"] == 1)
    }

    @Test func gateSkipFiresAgainWhenTheReasonChanges() {
        var d = EngineEventDeriver()
        var events: [Event] = []
        events += d.observe(at: 1, counters(idle: 1, skips: ["pressure": 1]))
        events += d.observe(at: 2, counters(idle: 2, skips: ["pressure": 1, "swapping": 1]))
        let skips = events.filter { $0.kind == "gate_skip" }
        #expect(skips.map(\.reason) == ["pressure", "swapping"])
    }

    @Test func aPieceRunBetweenRefusalsClearsTheReason() {
        var d = EngineEventDeriver()
        var events: [Event] = []
        events += d.observe(at: 1, counters(idle: 1, skips: ["pressure": 1]))
        events += d.observe(at: 2, counters(idle: 2, pieces: 1, skips: ["pressure": 1]))
        events += d.observe(at: 3, counters(idle: 3, pieces: 1, skips: ["pressure": 2]))
        #expect(events.filter { $0.kind == "gate_skip" }.count == 2)
    }

    @Test func idleEventsComeAtMostOncePerSecondWithTheDeltas() {
        var d = EngineEventDeriver()
        var events: [Event] = []
        events += d.observe(at: 0, counters(idle: 2, pieces: 1))
        events += d.observe(at: second / 2, counters(idle: 5, pieces: 3))
        events += d.observe(at: second, counters(idle: 9, pieces: 4, skips: ["lowFree": 2]))
        events += d.observe(at: second + second / 4, counters(idle: 9, pieces: 4, skips: ["lowFree": 2]))
        let idle = events.filter { $0.kind == "idle" }
        #expect(idle.count == 2)
        #expect(idle[0].tNanos == 0)
        #expect(idle[0].values?["idle_calls"] == 2)
        #expect(idle[0].values?["pieces_run"] == 1)
        // Second event at t = 1 s carries the changes since the first: 7 idle calls, 3 pieces, 2 skips.
        #expect(idle[1].tNanos == second)
        #expect(idle[1].values?["idle_calls"] == 7)
        #expect(idle[1].values?["pieces_run"] == 3)
        #expect(idle[1].values?["skips"] == 2)
    }

    @Test func noIdleEventWhenNothingChanged() {
        var d = EngineEventDeriver()
        #expect(d.observe(at: 0, counters()).isEmpty)
        #expect(d.observe(at: 5 * second, counters()).isEmpty)
    }
}

@Suite struct EngineMetadataTests {
    private func meta(engine: String?, config: [String: JSONNode]?) -> RunMetadata {
        RunMetadata(
            run: "a2-serving", arguments: [], startedAt: Date(timeIntervalSince1970: 0),
            endedAt: Date(timeIntervalSince1970: 1), exitCode: 0,
            source: SourceInfo(gitCommit: "a", gitDirty: false, patchHashes: [:], vendorPins: [:]),
            model: ModelInfo(directory: "/m", revision: nil, weightHash: "h", weightFiles: [:]),
            machineStart: MachineInfo(
                chip: "c", gpuCores: 1, ramBytes: 1, macOSVersion: "1", powerSource: "AC Power",
                lowPowerMode: false, thermalState: "nominal"),
            machineEnd: MachineInfo(
                chip: "c", gpuCores: 1, ramBytes: 1, macOSVersion: "1", powerSource: "AC Power",
                lowPowerMode: false, thermalState: "nominal"),
            engine: engine, engineConfig: config)
    }

    @Test func engineAndConfigRoundTrip() throws {
        let m = meta(engine: "enginev2", config: ["maxConcurrentRequests": .int(4)])
        let data = try EvidenceBundle.encoder(pretty: false).encode(m)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains("\"engine\":\"enginev2\""))
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        let back = try dec.decode(RunMetadata.self, from: data)
        #expect(back.engine == "enginev2")
        #expect(back.engineConfig == ["maxConcurrentRequests": .int(4)])
    }

    @Test func metadataWrittenBeforeM1StillDecodes() throws {
        let m = meta(engine: nil, config: nil)
        let data = try EvidenceBundle.encoder(pretty: false).encode(m)
        #expect(!String(decoding: data, as: UTF8.self).contains("engine"))
        let dec = JSONDecoder()
        dec.dateDecodingStrategy = .iso8601
        #expect(try dec.decode(RunMetadata.self, from: data).engine == nil)
    }

    @Test func engineConfigRecordNamesEveryFieldOfSection82() {
        let r = EngineConfigRecord(
            backend: "contiguous", kvBytes: 768 << 20, kvDType: "bfloat16", maxConcurrentRequests: 4,
            prefillChunkSize: 512, maxPrefillRowsPerStep: 1, prefixCache: false,
            mtpInactiveReason: "no drafter", maxAdaptersPerBatch: 4,
            gate: ["headroomBytes": .int(5), "minFreeBytes": .int(0), "swapQuietSeconds": .number(10)])
        guard case .object(let o) = r.json else { Issue.record("not an object"); return }
        for key in [
            "backend", "kvBytes", "kvDType", "maxConcurrentRequests", "prefillChunkSize",
            "maxPrefillRowsPerStep", "prefixCache", "mtpInactiveReason", "maxAdaptersPerBatch", "gate",
        ] { #expect(o[key] != nil, "missing \(key)") }
        #expect(o["prefixCache"] == .string("off"))
        #expect(o["kvBytes"] == .int(768 << 20))
    }

    @Test func eventsCarryAReasonWhenGiven() throws {
        let e = Event(tNanos: 1, kind: "gate_skip", reason: "pressure")
        let data = try EvidenceBundle.encoder(pretty: false).encode(e)
        #expect(String(decoding: data, as: UTF8.self).contains("\"reason\":\"pressure\""))
        let plain = try EvidenceBundle.encoder(pretty: false).encode(Event(tNanos: 1, kind: "x"))
        #expect(!String(decoding: plain, as: UTF8.self).contains("reason"))
    }
}

@Suite struct EquivalenceTests {
    private func snap(_ bits: [UInt32], shape: [Int]? = nil, dtype: String = "float32") -> ArraySnapshot {
        ArraySnapshot(shape: shape ?? [bits.count], dtype: dtype, bits: bits)
    }

    @Test func identicalRunsAreEquivalent() {
        let r = Equivalence.compare(
            lossesA: [1.5, 2.5], lossesB: [1.5, 2.5],
            arraysA: ["w": snap([1, 2, 3])], arraysB: ["w": snap([1, 2, 3])])
        #expect(r.identical)
        #expect(r.stepsCompared == 2)
        #expect(r.lossMismatches.isEmpty)
        #expect(r.arrayMismatches.isEmpty)
    }

    @Test func aOneBitLossDifferenceIsReportedAtItsStep() {
        let a: [Float] = [1.0, 2.0, 3.0]
        var b = a
        b[1] = Float(bitPattern: a[1].bitPattern ^ 1)
        let r = Equivalence.compare(lossesA: a, lossesB: b, arraysA: [:], arraysB: [:])
        #expect(!r.identical)
        #expect(r.lossMismatches == [1])
    }

    @Test func nanLossesAreComparedByBitsNotByValue() {
        let nan = Float(bitPattern: 0x7FC0_0000)
        let r = Equivalence.compare(lossesA: [nan], lossesB: [nan], arraysA: [:], arraysB: [:])
        #expect(r.identical)
    }

    @Test func zeroAndNegativeZeroDiffer() {
        let r = Equivalence.compare(lossesA: [0.0], lossesB: [-0.0], arraysA: [:], arraysB: [:])
        #expect(r.lossMismatches == [0])
    }

    @Test func differingLossCountsAreNotEquivalent() {
        let r = Equivalence.compare(lossesA: [1, 2, 3], lossesB: [1, 2], arraysA: [:], arraysB: [:])
        #expect(!r.identical)
        #expect(r.stepsCompared == 2)
        #expect(r.lossCountMismatch)
    }

    @Test func aOneBitArrayDifferenceNamesTheArray() {
        let r = Equivalence.compare(
            lossesA: [], lossesB: [],
            arraysA: ["a": snap([1, 2]), "b": snap([5, 6])], arraysB: ["a": snap([1, 2]), "b": snap([5, 7])])
        #expect(!r.identical)
        #expect(r.arrayMismatches == ["b"])
    }

    @Test func shapeOrDtypeOrMissingKeysAreMismatches() {
        let r = Equivalence.compare(
            lossesA: [], lossesB: [],
            arraysA: ["s": snap([1, 2], shape: [2]), "d": snap([1], dtype: "float32"), "only": snap([1])],
            arraysB: ["s": snap([1, 2], shape: [1, 2]), "d": snap([1], dtype: "bfloat16"), "extra": snap([1])])
        #expect(r.arrayMismatches == ["d", "extra", "only", "s"])
    }

    @Test func jsonRecordsTheVerdictInputs() {
        let r = Equivalence.compare(lossesA: [1], lossesB: [1], arraysA: ["w": snap([1])], arraysB: ["w": snap([2])])
        guard case .object(let o) = r.json else { Issue.record("not an object"); return }
        #expect(o["identical"] == .bool(false))
        #expect(o["steps_compared"] == .int(1))
        #expect(o["loss_mismatches"] == .array([]))
        #expect(o["array_mismatches"] == .array([.string("w")]))
        #expect(o["arrays_compared"] == .int(1))
    }
}

@Suite struct UnknownLimitVerdictTests {
    @Test func aLimitThatCouldNotBeComputedFailsAndStillEncodes() throws {
        // No micro-step ran, so there is no piece p99 and the limit is unknown.
        let v = Verdict.atMost("ttft_p99_seconds", value: 3, limit: nil)
        #expect(!v.pass)
        #expect(v.value == nil)
        _ = try EvidenceBundle.encoder(pretty: false).encode(v)
        let nan = Verdict.atMost("x", value: 1, limit: .nan)
        #expect(!nan.pass)
        _ = try EvidenceBundle.encoder(pretty: false).encode(nan)
    }

    @Test func aKnownLimitBehavesLikeTheOriginalConstructor() {
        #expect(Verdict.atMost("x", value: 1, limit: 2) == Verdict.atMost("x", value: 1, threshold: 2))
        #expect(!Verdict.atMost("x", value: 3, limit: 2).pass)
    }
}
