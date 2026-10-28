// System-wide sample tests: docs/design/0002-measurement-and-evidence.md, amendments 4 to 7 (2026-10-28).

import Foundation
import Testing

@testable import ULIMeasure

private func base(
    t: Double = 0,
    sysFreeBytes: Int? = nil, sysCompressedBytes: Int? = nil, sysWiredBytes: Int? = nil,
    sysSwapins: Int? = nil, sysSwapouts: Int? = nil, sysSwapUsedBytes: Int? = nil,
    sysMemoryPressure: Int? = nil, sysCPUBusy: Double? = nil, gpuUtilization: Double? = nil
) -> Sample {
    Sample(
        tSeconds: t, mlxActive: 1, mlxPeak: 2, mlxCache: 3, residentBytes: 4,
        thermalState: "nominal", powerSource: "AC Power",
        sysFreeBytes: sysFreeBytes, sysCompressedBytes: sysCompressedBytes,
        sysWiredBytes: sysWiredBytes, sysSwapins: sysSwapins, sysSwapouts: sysSwapouts,
        sysSwapUsedBytes: sysSwapUsedBytes, sysMemoryPressure: sysMemoryPressure,
        sysCPUBusy: sysCPUBusy, gpuUtilization: gpuUtilization)
}

private let newKeys = [
    "sysFreeBytes", "sysCompressedBytes", "sysWiredBytes", "sysSwapins", "sysSwapouts",
    "sysSwapUsedBytes", "sysMemoryPressure", "sysCPUBusy", "gpuUtilization",
]

@Suite struct SampleSystemFieldsTests {
    @Test func oldFormatLineDecodesWithNewFieldsNil() throws {
        let line = """
            {"tSeconds":1.5,"mlxActive":10,"mlxPeak":20,"mlxCache":30,"residentBytes":40,\
            "thermalState":"nominal","powerSource":"AC Power"}
            """
        let s = try JSONDecoder().decode(Sample.self, from: Data(line.utf8))
        #expect(s.tSeconds == 1.5)
        #expect(s.mlxActive == 10)
        #expect(s.powerSource == "AC Power")
        #expect(s.sysFreeBytes == nil)
        #expect(s.sysCompressedBytes == nil)
        #expect(s.sysWiredBytes == nil)
        #expect(s.sysSwapins == nil)
        #expect(s.sysSwapouts == nil)
        #expect(s.sysSwapUsedBytes == nil)
        #expect(s.sysMemoryPressure == nil)
        #expect(s.sysCPUBusy == nil)
        #expect(s.gpuUtilization == nil)
    }

    @Test func newFieldsRoundTrip() throws {
        let s = base(
            t: 2.0, sysFreeBytes: 1_000, sysCompressedBytes: 2_000, sysWiredBytes: 3_000,
            sysSwapins: 4, sysSwapouts: 5, sysSwapUsedBytes: 6_000, sysMemoryPressure: 2,
            sysCPUBusy: 0.25, gpuUtilization: 61.5)
        let data = try JSONEncoder().encode(s)
        let back = try JSONDecoder().decode(Sample.self, from: data)
        #expect(back == s)
        #expect(back.sysFreeBytes == 1_000)
        #expect(back.sysMemoryPressure == 2)
        #expect(back.gpuUtilization == 61.5)
    }

    @Test func nilFieldsAreOmittedWhenEncoded() throws {
        let data = try JSONEncoder().encode(base())
        let obj = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        for key in newKeys { #expect(obj[key] == nil, "key \(key) should be absent") }
        #expect(obj["tSeconds"] != nil)
        #expect(obj["powerSource"] != nil)
    }

    @Test func presentFieldsAreWrittenUnderTheirNames() throws {
        let data = try JSONEncoder().encode(base(sysFreeBytes: 7, gpuUtilization: 9.0))
        let obj = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(obj["sysFreeBytes"] != nil)
        #expect(obj["gpuUtilization"] != nil)
        #expect(obj["sysSwapouts"] == nil)
    }
}

@Suite struct SystemProbePureTests {
    @Test func cpuBusyOnKnownTicks() throws {
        let a = CPUTicks(user: 0, system: 0, idle: 0, nice: 0)
        let b = CPUTicks(user: 30, system: 10, idle: 50, nice: 10)
        let busy = try #require(SystemProbe.cpuBusy(from: a, to: b))
        #expect(abs(busy - 0.5) < 1e-12)
    }

    @Test func cpuBusyUsesTheDeltaNotTheTotals() throws {
        let a = CPUTicks(user: 1_000, system: 500, idle: 8_000, nice: 0)
        let b = CPUTicks(user: 1_010, system: 505, idle: 8_085, nice: 0)
        // elapsed 100 ticks, 15 busy
        let busy = try #require(SystemProbe.cpuBusy(from: a, to: b))
        #expect(abs(busy - 0.15) < 1e-12)
    }

    @Test func cpuBusyIsNilWhenNoTickElapsed() {
        let a = CPUTicks(user: 5, system: 6, idle: 7, nice: 8)
        #expect(SystemProbe.cpuBusy(from: a, to: a) == nil)
    }

    @Test func cpuBusyIsNilWhenACounterWentBackwards() {
        let a = CPUTicks(user: 100, system: 100, idle: 100, nice: 100)
        let b = CPUTicks(user: 90, system: 200, idle: 200, nice: 200)
        #expect(SystemProbe.cpuBusy(from: a, to: b) == nil)
        let c = CPUTicks(user: 200, system: 200, idle: 50, nice: 200)
        #expect(SystemProbe.cpuBusy(from: a, to: c) == nil)
    }

    @Test func pressureLevelPassesOneTwoFour() {
        #expect(SystemProbe.pressureLevel(1) == 1)
        #expect(SystemProbe.pressureLevel(2) == 2)
        #expect(SystemProbe.pressureLevel(4) == 4)
    }

    @Test func pressureLevelRejectsEverythingElse() {
        for raw in [0, 3, 5, -1, 8, 100] {
            #expect(SystemProbe.pressureLevel(raw) == nil, "raw \(raw)")
        }
    }

    @Test func gpuUtilizationReadsIntAndDouble() {
        #expect(SystemProbe.gpuUtilization(performanceStatistics: ["Device Utilization %": 37]) == 37.0)
        #expect(SystemProbe.gpuUtilization(performanceStatistics: ["Device Utilization %": 12.5]) == 12.5)
        #expect(
            SystemProbe.gpuUtilization(performanceStatistics: ["Device Utilization %": NSNumber(value: 80)])
                == 80.0)
        #expect(SystemProbe.gpuUtilization(performanceStatistics: ["Device Utilization %": 0]) == 0.0)
        #expect(SystemProbe.gpuUtilization(performanceStatistics: ["Device Utilization %": 100]) == 100.0)
    }

    @Test func gpuUtilizationNilWhenAbsentNonNumericOrOutOfRange() {
        #expect(SystemProbe.gpuUtilization(performanceStatistics: [:]) == nil)
        #expect(SystemProbe.gpuUtilization(performanceStatistics: ["Renderer Utilization %": 40]) == nil)
        #expect(SystemProbe.gpuUtilization(performanceStatistics: ["Device Utilization %": "37"]) == nil)
        #expect(SystemProbe.gpuUtilization(performanceStatistics: ["Device Utilization %": 150]) == nil)
        #expect(SystemProbe.gpuUtilization(performanceStatistics: ["Device Utilization %": -1]) == nil)
    }
}

@Suite struct SystemProbeLiveTests {
    @Test func vmSnapshotReadsThisMachine() throws {
        let vm = try #require(SystemProbe.vmSnapshot())
        #expect(vm.freeBytes > 0)
        #expect(vm.wiredBytes > 0)
        #expect(vm.compressedBytes >= 0)
        #expect(vm.swapins >= 0)
        #expect(vm.swapouts >= 0)
    }

    @Test func memoryPressureIsAKnownLevel() throws {
        let p = try #require(SystemProbe.memoryPressure())
        #expect([1, 2, 4].contains(p))
    }

    @Test func swapUsedIsNonNegative() throws {
        let swap = try #require(SystemProbe.swapUsedBytes())
        #expect(swap >= 0)
    }

    @Test func cpuTicksTwoReadingsGiveBusyShareInRangeOrNil() throws {
        let first = try #require(SystemProbe.cpuTicks())
        Thread.sleep(forTimeInterval: 0.2)
        let second = try #require(SystemProbe.cpuTicks())
        if let busy = SystemProbe.cpuBusy(from: first, to: second) {
            #expect(busy >= 0 && busy <= 1)
        }
    }

    @Test func gpuUtilizationIfReadableIsAPercentage() {
        if let g = SystemProbe.gpuUtilization() {
            #expect(g >= 0 && g <= 100)
        }
    }
}

@Suite struct MemorySourceSystemFieldsTests {
    @Test func defaultSourceFillsFreeMemoryAndPressure() {
        let s = Sampler.memorySource()()
        #expect(s.sysFreeBytes != nil)
        #expect(s.sysMemoryPressure != nil)
        if let f = s.sysFreeBytes { #expect(f > 0) }
        if let p = s.sysMemoryPressure { #expect([1, 2, 4].contains(p)) }
    }
}

@Suite struct SystemSummaryTests {
    @Test func emptyInputGivesAllNil() {
        let s = SystemSummary.of([])
        #expect(s.freeMinBytes == nil)
        #expect(s.freeMedianBytes == nil)
        #expect(s.freeMaxBytes == nil)
        #expect(s.memoryPressureMax == nil)
        #expect(s.swapouts == nil)
        #expect(s.cpuBusyMedian == nil)
        #expect(s.cpuBusyMax == nil)
        #expect(s.gpuUtilizationMedian == nil)
        #expect(s.gpuUtilizationMax == nil)
    }

    @Test func samplesWithoutAnySystemFieldGiveAllNil() {
        let s = SystemSummary.of([base(t: 0), base(t: 0.5)])
        #expect(s.freeMinBytes == nil)
        #expect(s.swapouts == nil)
        #expect(s.cpuBusyMax == nil)
        #expect(s.gpuUtilizationMax == nil)
        #expect(s.memoryPressureMax == nil)
    }

    @Test func freeMemoryMinMedianMax() {
        // Four values: nearest-rank p50 is rank ceil(0.5 * 4) = 2, so the second smallest.
        let samples = [400, 100, 300, 200].enumerated().map {
            base(t: Double($0.offset) * 0.5, sysFreeBytes: $0.element)
        }
        let s = SystemSummary.of(samples)
        #expect(s.freeMinBytes == 100)
        #expect(s.freeMedianBytes == 200)
        #expect(s.freeMaxBytes == 400)
    }

    @Test func freeMedianOfOddCount() {
        let samples = [30, 10, 20].map { base(sysFreeBytes: $0) }
        let s = SystemSummary.of(samples)
        #expect(s.freeMedianBytes == 20)
    }

    @Test func memoryPressureMaxIsTheWorstLevel() {
        let samples = [1, 1, 2, 1, 4, 2].map { base(sysMemoryPressure: $0) }
        #expect(SystemSummary.of(samples).memoryPressureMax == 4)
        #expect(SystemSummary.of([base(sysMemoryPressure: 1), base(sysMemoryPressure: 1)]).memoryPressureMax == 1)
    }

    @Test func swapoutsIsLastMinusFirst() {
        let samples = [
            base(t: 0, sysSwapouts: 1_000),
            base(t: 0.5, sysSwapouts: 1_010),
            base(t: 1.0, sysSwapouts: 1_250),
        ]
        #expect(SystemSummary.of(samples).swapouts == 250)
    }

    @Test func swapoutsSingleSampleIsZero() {
        #expect(SystemSummary.of([base(sysSwapouts: 777)]).swapouts == 0)
    }

    @Test func swapoutsSkipsSamplesWithoutTheField() {
        let samples = [
            base(t: 0, sysSwapouts: nil),
            base(t: 0.5, sysSwapouts: 100),
            base(t: 1.0, sysSwapouts: nil),
            base(t: 1.5, sysSwapouts: 160),
            base(t: 2.0, sysSwapouts: nil),
        ]
        #expect(SystemSummary.of(samples).swapouts == 60)
    }

    @Test func cpuBusyMedianAndMax() throws {
        let samples = [0.9, 0.1, 0.5, 0.3].map { base(sysCPUBusy: $0) }
        let s = SystemSummary.of(samples)
        // nearest-rank p50 of 0.1 0.3 0.5 0.9 is rank 2.
        #expect(abs(try #require(s.cpuBusyMedian) - 0.3) < 1e-12)
        #expect(abs(try #require(s.cpuBusyMax) - 0.9) < 1e-12)
    }

    @Test func gpuUtilizationMedianAndMax() throws {
        let samples = [10.0, 90.0, 50.0].map { base(gpuUtilization: $0) }
        let s = SystemSummary.of(samples)
        #expect(abs(try #require(s.gpuUtilizationMedian) - 50.0) < 1e-12)
        #expect(abs(try #require(s.gpuUtilizationMax) - 90.0) < 1e-12)
    }

    @Test func eachStatisticSkipsSamplesLackingThatField() throws {
        let samples = [
            base(t: 0, sysFreeBytes: 500, sysCPUBusy: 0.2),
            base(t: 0.5, sysFreeBytes: nil, sysCPUBusy: 0.8),
            base(t: 1.0, sysFreeBytes: 100, sysCPUBusy: nil, gpuUtilization: 70),
            base(t: 1.5),
        ]
        let s = SystemSummary.of(samples)
        #expect(s.freeMinBytes == 100)
        #expect(s.freeMaxBytes == 500)
        #expect(abs(try #require(s.cpuBusyMax) - 0.8) < 1e-12)
        // two cpu values 0.2 and 0.8: nearest-rank p50 is rank 1.
        #expect(abs(try #require(s.cpuBusyMedian) - 0.2) < 1e-12)
        #expect(abs(try #require(s.gpuUtilizationMax) - 70) < 1e-12)
        #expect(abs(try #require(s.gpuUtilizationMedian) - 70) < 1e-12)
        #expect(s.memoryPressureMax == nil)
        #expect(s.swapouts == nil)
    }
}
