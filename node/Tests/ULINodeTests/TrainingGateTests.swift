// Design 0004 section 11.3, N31: the training gate with injected readings.
//
// Design 0006 section 5.4 and acceptance test M3-G1 amend it: warning pressure pauses training
// only while the available memory is under a fraction of physical memory, critical pressure
// always pauses, and every pause is logged once with the gate's inputs. Readings, the clock and
// the logger are all injected; nothing here probes the real machine.
//
// The contract's signatures, as these tests call them:
//   TrainingGate.Reading(mlxActive:, mlxLimit:, pressure:, freeBytes:, availableBytes:,
//                        swapouts:, physicalBytes:)       (labels in this order; the old five
//                                                           keep their relative order)
//   TrainingGate(headroomBytes:, minFreeBytes:, swapQuietSeconds:, minAvailableFractionOnWarning:,
//                now:, read:, log:)                       (the fraction defaults to 0.20)
//   TrainingGate.Reason: mlxHeadroom, criticalPressure, warningLowAvailable, lowFree, swapping,
//                        unreadable                       (`pressure` is gone)

import Foundation
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("TrainingGate")
    struct TrainingGateTests {
        /// The gate's log lines, in the order written.
        final class LogCapture: @unchecked Sendable {
            private let lock = NSLock()
            private var storage: [String] = []
            func append(_ line: String) { lock.withLock { storage.append(line) } }
            var lines: [String] { lock.withLock { storage } }
        }

        /// A gate whose readings, clock and logger the test sets.
        final class Fixture: @unchecked Sendable {
            let lock = NSLock()
            let logs = LogCapture()
            private var reading: TrainingGate.Reading
            private var time = 0.0
            init(_ reading: TrainingGate.Reading) { self.reading = reading }
            func set(_ r: TrainingGate.Reading) { lock.withLock { reading = r } }
            func setTime(_ t: Double) { lock.withLock { time = t } }

            /// Every optional argument left at its default, including the 0.20 fraction.
            func gate() -> TrainingGate {
                TrainingGate(
                    now: { [self] in lock.withLock { time } },
                    read: { [self] in lock.withLock { reading } },
                    log: { [logs] line in logs.append(line) })
            }

            func gate(minAvailableFractionOnWarning fraction: Double) -> TrainingGate {
                TrainingGate(
                    minAvailableFractionOnWarning: fraction,
                    now: { [self] in lock.withLock { time } },
                    read: { [self] in lock.withLock { reading } },
                    log: { [logs] line in logs.append(line) })
            }

            func gate(minFreeBytes: Int) -> TrainingGate {
                TrainingGate(
                    minFreeBytes: minFreeBytes,
                    now: { [self] in lock.withLock { time } },
                    read: { [self] in lock.withLock { reading } },
                    log: { [logs] line in logs.append(line) })
            }
        }

        // Pressure levels as SystemProbe.memoryPressure() reports them.
        static let normal = 1
        static let warning = 2
        static let critical = 4

        /// The 16 GiB development Mac.
        static let physical = 16 << 30

        /// `p` percent of `total`, rounded down.
        static func percent(_ p: Int, of total: Int = physical) -> Int { total * p / 100 }

        static let healthy = reading()

        static func reading(
            active: Int = 0, limit: Int = 12_000_000_000, pressure: Int? = 1,
            free: Int? = 4 << 30, available: Int? = 8 << 30, swapouts: Int? = 0,
            physical: Int = TrainingGateTests.physical
        ) -> TrainingGate.Reading {
            .init(
                mlxActive: active, mlxLimit: limit, pressure: pressure, freeBytes: free,
                availableBytes: available, swapouts: swapouts, physicalBytes: physical)
        }

        /// A reading whose every field is a distinct number, so a log line that names an input
        /// cannot match it by accident. Normal pressure; `edit` makes it refuse.
        static func logged(_ edit: (inout TrainingGate.Reading) -> Void = { _ in })
            -> TrainingGate.Reading
        {
            var r = TrainingGate.Reading(
                mlxActive: 1_111_111_111, mlxLimit: 12_222_222_222, pressure: normal,
                freeBytes: 3_333_333_333, availableBytes: 1_555_555_555, swapouts: 7_777,
                physicalBytes: 17_179_869_184)
            edit(&r)
            return r
        }

        /// A gate that has seen the swap-out counter rise at t=1 and is read again at t=2.
        static func afterRecentSwapRise(on r: TrainingGate.Reading) -> (Fixture, TrainingGate) {
            var before = r
            before.swapouts = 5
            var after = r
            after.swapouts = 6
            let f = Fixture(before)
            let gate = f.gate()
            f.setTime(0)
            _ = gate.check()
            f.set(after)
            f.setTime(1)
            _ = gate.check()
            f.setTime(2)
            return (f, gate)
        }

        /// Asserts `line` is one line that names `reason` and every input of `reading`: each
        /// field's name followed, within a few characters, by its value as plain decimal digits.
        /// A nil input only has to be named.
        static func expectLine(
            _ line: String, names reason: TrainingGate.Reason, reading r: TrainingGate.Reading,
            sourceLocation: SourceLocation = #_sourceLocation
        ) {
            #expect(
                line.contains(reason.rawValue), "no \(reason.rawValue) in: \(line)",
                sourceLocation: sourceLocation)
            #expect(!line.contains("\n"), "more than one line: \(line)", sourceLocation: sourceLocation)
            let inputs: [(String, Int?)] = [
                ("mlxActive", r.mlxActive), ("mlxLimit", r.mlxLimit), ("pressure", r.pressure),
                ("freeBytes", r.freeBytes), ("availableBytes", r.availableBytes),
                ("swapouts", r.swapouts), ("physicalBytes", r.physicalBytes),
            ]
            for (name, value) in inputs {
                guard let value else {
                    #expect(
                        line.contains(name), "input \(name) not named in: \(line)",
                        sourceLocation: sourceLocation)
                    continue
                }
                let pattern = "\(name)\\D{0,16}\(value)(?!\\d)"
                #expect(
                    line.range(of: pattern, options: .regularExpression) != nil,
                    "\(name)=\(value) not in: \(line)", sourceLocation: sourceLocation)
            }
        }

        // MARK: N31, the checks that predate M3

        @Test("N31_mlxHeadroomRefusesWhenActivePlusHeadroomReachesTheLimit")
        func n31Headroom() {
            let f = Fixture(Self.reading(active: 10_000_000_000, limit: 11_000_000_000))
            #expect(f.gate().check() == .mlxHeadroom)
        }

        @Test("N31_pressureRefusesAsCriticalOrAsWarningWithLowAvailableMemory")
        func n31Pressure() {
            let warning = Fixture(
                Self.reading(pressure: Self.warning, available: Self.percent(10)))
            #expect(warning.gate().check() == .warningLowAvailable)
            let critical = Fixture(Self.reading(pressure: Self.critical))
            #expect(critical.gate().check() == .criticalPressure)
        }

        @Test("N31_lowFreeRefusesBelowOneGiB")
        func n31LowFree() {
            let f = Fixture(Self.reading(free: 512 << 20))
            #expect(f.gate().check() == .lowFree)
        }

        @Test("N31_swapOutsRefuseInsideTheQuietWindowOnly")
        func n31Swapping() {
            let f = Fixture(Self.reading(swapouts: 5))
            let gate = f.gate()
            f.setTime(0)
            _ = gate.check()  // baseline reading, swap-outs 5 at t=0
            f.set(Self.reading(swapouts: 6))
            f.setTime(1)
            _ = gate.check()  // the counter rose at t=1
            f.setTime(5)
            #expect(gate.check() == .swapping)
            f.setTime(11.5)
            #expect(gate.check() == nil)
        }

        @Test("N31_anUnavailableReadingIsUnreadable")
        func n31Unreadable() {
            let f = Fixture(Self.reading(pressure: nil))
            #expect(f.gate().check() == .unreadable)
        }

        @Test("N31_aHealthyMachineTrains")
        func n31Healthy() {
            let f = Fixture(
                Self.reading(
                    active: 6_000_000_000, limit: 12_000_000_000, pressure: 1, free: 4 << 30,
                    swapouts: 0))
            let gate = f.gate()
            #expect(gate.check() == nil)
            f.setTime(30)
            #expect(gate.check() == nil)
            let again = Fixture(Self.healthy)
            #expect(again.gate().check() == nil)
        }

        // MARK: M3-G1, the pressure policy (design 0006 section 5.4)

        @Test("M3G1_pressureSplitsIntoCriticalPressureAndWarningLowAvailable")
        func m3g1Reasons() {
            let names = Set(TrainingGate.Reason.allCases.map(\.rawValue))
            #expect(
                names == [
                    "mlxHeadroom", "criticalPressure", "warningLowAvailable", "lowFree",
                    "swapping", "unreadable",
                ])
            #expect(TrainingGate.Reason(rawValue: "pressure") == nil)
        }

        @Test("M3G1_normalPressureTrainsWhateverIsAvailable")
        func m3g1Normal() {
            let ample = Fixture(Self.reading(pressure: Self.normal, available: Self.percent(50)))
            #expect(ample.gate().check() == nil)
            let scarce = Fixture(Self.reading(pressure: Self.normal, available: Self.percent(1)))
            #expect(scarce.gate().check() == nil)
        }

        @Test("M3G1_warningWithAtLeastTwentyPercentAvailableTrains")
        func m3g1WarningAmple() {
            for p in [25, 44, 90, 100] {
                let f = Fixture(Self.reading(pressure: Self.warning, available: Self.percent(p)))
                #expect(f.gate().check() == nil, "\(p)% available")
            }
        }

        @Test("M3G1_warningWithLessThanTwentyPercentAvailableRefusesAsWarningLowAvailable")
        func m3g1WarningLow() {
            for p in [0, 1, 10, 19] {
                let f = Fixture(Self.reading(pressure: Self.warning, available: Self.percent(p)))
                #expect(f.gate().check() == .warningLowAvailable, "\(p)% available")
            }
        }

        @Test("M3G1_theTwentyPercentBoundaryIsInclusive")
        func m3g1Boundary() {
            // 10 GB of physical memory makes twenty percent exactly 2 GB.
            let ten = 10_000_000_000
            let at = Fixture(
                Self.reading(pressure: Self.warning, available: 2_000_000_000, physical: ten))
            #expect(at.gate().check() == nil, "exactly 20% must train")
            let under = Fixture(
                Self.reading(pressure: Self.warning, available: 1_999_999_999, physical: ten))
            #expect(under.gate().check() == .warningLowAvailable, "one byte under 20% must refuse")
            // 16 GiB: twenty percent is 3_435_973_836.8 bytes.
            let over16 = Fixture(
                Self.reading(pressure: Self.warning, available: 3_435_973_837))
            #expect(over16.gate().check() == nil)
            let under16 = Fixture(
                Self.reading(pressure: Self.warning, available: 3_435_973_836))
            #expect(under16.gate().check() == .warningLowAvailable)
        }

        @Test("M3G1_aCustomFractionMovesTheWarningThreshold")
        func m3g1CustomFraction() {
            // Half of 16 GiB is 8 GiB exactly.
            let belowHalf = Fixture(
                Self.reading(pressure: Self.warning, available: 6 << 30))
            #expect(
                belowHalf.gate(minAvailableFractionOnWarning: 0.5).check() == .warningLowAvailable,
                "37.5% available is under a 0.5 fraction")
            let atHalf = Fixture(Self.reading(pressure: Self.warning, available: 8 << 30))
            #expect(atHalf.gate(minAvailableFractionOnWarning: 0.5).check() == nil)
            // 12% available refuses at the default and trains once the fraction is 0.10.
            let twelve = Fixture(Self.reading(pressure: Self.warning, available: Self.percent(12)))
            #expect(twelve.gate().check() == .warningLowAvailable)
            #expect(twelve.gate(minAvailableFractionOnWarning: 0.10).check() == nil)
        }

        @Test("M3G1_criticalPressureRefusesAsCriticalPressureWhateverIsAvailable")
        func m3g1Critical() {
            let ample = Fixture(Self.reading(pressure: Self.critical, available: Self.percent(90)))
            #expect(ample.gate().check() == .criticalPressure)
            let scarce = Fixture(Self.reading(pressure: Self.critical, available: Self.percent(5)))
            #expect(scarce.gate().check() == .criticalPressure)
        }

        @Test("M3G1_warningWithNoAvailableReadingIsUnreadable")
        func m3g1WarningUnreadable() {
            let f = Fixture(Self.reading(pressure: Self.warning, available: nil))
            #expect(f.gate().check() == .unreadable)
        }

        @Test("M3G1_theChecksKeepTheirOrder")
        func m3g1Order() {
            let tight = 512 << 20  // under the one GiB free-memory floor
            // MLX headroom is first, ahead of critical pressure.
            let headroom = Fixture(
                Self.reading(active: 11_000_000_000, limit: 12_000_000_000, pressure: Self.critical))
            #expect(headroom.gate().check() == .mlxHeadroom)
            // An unreadable pressure comes before the free-memory floor.
            let unreadable = Fixture(Self.reading(pressure: nil, free: tight))
            #expect(unreadable.gate().check() == .unreadable)
            // Pressure comes before the free-memory floor.
            let critical = Fixture(Self.reading(pressure: Self.critical, free: tight))
            #expect(critical.gate().check() == .criticalPressure)
            let warningLow = Fixture(
                Self.reading(pressure: Self.warning, free: tight, available: Self.percent(5)))
            #expect(warningLow.gate().check() == .warningLowAvailable)
            // Pressure comes before swap-outs.
            let (_, criticalGate) = Self.afterRecentSwapRise(
                on: Self.reading(pressure: Self.critical))
            #expect(criticalGate.check() == .criticalPressure)
            // The free-memory floor comes before swap-outs.
            let (_, lowFreeGate) = Self.afterRecentSwapRise(on: Self.reading(free: tight))
            #expect(lowFreeGate.check() == .lowFree)
            // A warning with ample available memory passes the pressure check and then meets
            // the free-memory floor and the swap-out window like any other reading.
            let warningTight = Fixture(
                Self.reading(pressure: Self.warning, free: tight, available: Self.percent(44)))
            #expect(warningTight.gate().check() == .lowFree)
            let (_, warningGate) = Self.afterRecentSwapRise(
                on: Self.reading(pressure: Self.warning, available: Self.percent(44)))
            #expect(warningGate.check() == .swapping)
        }

        @Test("M3G1_theM2StallTrainsWarningPressureWith44PercentAvailableAndNoSwapRise")
        func m3g1M2Stall() {
            // M2 close, "The gate stall": from 23:58 UTC pressure sat at warning with 44% of
            // memory available, swap-outs did not rise, and the old gate refused for about 55
            // minutes. Free memory is low on a healthy Mac (reclaimable cache is not free), so
            // the gate is built as live() builds it: no free-memory floor.
            let stalled = Self.reading(
                pressure: Self.warning, free: 512 << 20, available: Self.percent(44),
                swapouts: 1_234)
            let f = Fixture(stalled)
            let gate = f.gate(minFreeBytes: 0)
            for minute in 0...55 {
                f.setTime(Double(minute) * 60)
                #expect(gate.check() == nil, "refused at minute \(minute)")
            }
            #expect(f.logs.lines.isEmpty, "a gate that never refused logged: \(f.logs.lines)")
        }

        // MARK: M3-G1, the log (design 0006 section 5.4)

        @Test("M3G1_everyRefusalLogsOneLineWithItsReasonAndEveryInput")
        func m3g1LogsEachReason() throws {
            let cases: [(TrainingGate.Reason, TrainingGate.Reading)] = [
                (.mlxHeadroom, Self.logged { $0.mlxActive = 11_000_000_017 }),
                (.criticalPressure, Self.logged { $0.pressure = Self.critical }),
                (.warningLowAvailable, Self.logged { $0.pressure = Self.warning }),
                (.lowFree, Self.logged { $0.freeBytes = 777_777_777 }),
                (.unreadable, Self.logged { $0.pressure = Self.warning; $0.availableBytes = nil }),
            ]
            for (reason, reading) in cases {
                let f = Fixture(reading)
                f.setTime(0)
                #expect(f.gate().check() == reason, "reading for \(reason)")
                let lines = f.logs.lines
                try #require(lines.count == 1, "\(reason) logged \(lines.count) lines: \(lines)")
                Self.expectLine(lines[0], names: reason, reading: reading)
            }
        }

        @Test("M3G1_repeatedIdenticalRefusalsLogNothingMore")
        func m3g1RepeatedRefusals() {
            let low = Self.logged { $0.pressure = Self.warning }
            let f = Fixture(low)
            let gate = f.gate()
            for second in 0..<20 {
                f.setTime(Double(second))
                #expect(gate.check() == .warningLowAvailable)
            }
            #expect(f.logs.lines.count == 1, "logged: \(f.logs.lines)")
        }

        @Test("M3G1_theSameReasonWithChangedInputsLogsNothingMore")
        func m3g1SameReasonNewInputs() {
            let f = Fixture(Self.logged { $0.pressure = Self.warning })
            let gate = f.gate()
            f.setTime(0)
            #expect(gate.check() == .warningLowAvailable)
            // Still under 20% of 16 GiB, with different numbers.
            f.set(Self.logged { $0.pressure = Self.warning; $0.availableBytes = 2_500_000_000 })
            f.setTime(1)
            #expect(gate.check() == .warningLowAvailable)
            f.set(Self.logged { $0.pressure = Self.warning; $0.availableBytes = 100 })
            f.setTime(2)
            #expect(gate.check() == .warningLowAvailable)
            #expect(f.logs.lines.count == 1, "logged: \(f.logs.lines)")
        }

        @Test("M3G1_aNewReasonLogsOneNewLineNamingItsReasonAndInputs")
        func m3g1ReasonChanges() throws {
            let steps: [(TrainingGate.Reason, TrainingGate.Reading)] = [
                (.warningLowAvailable, Self.logged { $0.pressure = Self.warning }),
                (
                    .criticalPressure,
                    Self.logged { $0.pressure = Self.critical; $0.availableBytes = 1_666_666_666 }
                ),
                (.mlxHeadroom, Self.logged { $0.mlxActive = 11_000_000_017; $0.swapouts = 8_888 }),
                (.lowFree, Self.logged { $0.freeBytes = 777_777_777; $0.swapouts = 9_999 }),
            ]
            let f = Fixture(steps[0].1)
            let gate = f.gate()
            var at = 0.0
            for (index, step) in steps.enumerated() {
                f.set(step.1)
                for _ in 0..<3 {  // repeats of one reason add nothing
                    f.setTime(at)
                    at += 1
                    #expect(gate.check() == step.0, "step \(index)")
                }
                let lines = f.logs.lines
                try #require(lines.count == index + 1, "after step \(index): \(lines)")
                Self.expectLine(lines[index], names: step.0, reading: step.1)
            }
        }

        @Test("M3G1_allowingTrainingAgainLogsOneLine")
        func m3g1AllowedAgain() throws {
            let f = Fixture(Self.logged { $0.pressure = Self.warning })
            let gate = f.gate()
            f.setTime(0)
            #expect(gate.check() == .warningLowAvailable)
            #expect(f.logs.lines.count == 1)
            // Memory frees up: one line, then silence while training stays allowed.
            f.set(Self.logged { $0.pressure = Self.normal })
            for second in 1...5 {
                f.setTime(Double(second))
                #expect(gate.check() == nil)
            }
            let lines = f.logs.lines
            try #require(lines.count == 2, "logged: \(lines)")
            #expect(!lines[1].contains("\n"), "more than one line: \(lines[1])")
            #expect(lines[1] != lines[0], "the allow line repeats the refusal line")
        }

        @Test("M3G1_aRefusalAfterRecoveryLogsAgain")
        func m3g1RefuseAfterRecovery() throws {
            let low = Self.logged { $0.pressure = Self.warning }
            let f = Fixture(low)
            let gate = f.gate()
            f.setTime(0)
            #expect(gate.check() == .warningLowAvailable)
            f.set(Self.logged())
            f.setTime(1)
            #expect(gate.check() == nil)
            f.set(low)
            f.setTime(2)
            #expect(gate.check() == .warningLowAvailable)
            f.setTime(3)
            #expect(gate.check() == .warningLowAvailable)
            let lines = f.logs.lines
            try #require(lines.count == 3, "logged: \(lines)")
            Self.expectLine(lines[0], names: .warningLowAvailable, reading: low)
            Self.expectLine(lines[2], names: .warningLowAvailable, reading: low)
        }

        @Test("M3G1_aGateThatNeverRefusedLogsNothing")
        func m3g1NeverRefused() {
            let f = Fixture(Self.logged())
            let gate = f.gate()
            for second in 0..<30 {
                f.setTime(Double(second))
                #expect(gate.check() == nil)
            }
            #expect(f.logs.lines.isEmpty, "logged: \(f.logs.lines)")
        }

        @Test("M3G1_aSwapRefusalLogsOnceAndItsEndLogsOnce")
        func m3g1SwapLifecycle() throws {
            let base = Self.logged()  // normal pressure, swap-outs 7_777
            var risen = base
            risen.swapouts = 7_778
            let f = Fixture(base)
            let gate = f.gate()
            f.setTime(0)
            #expect(gate.check() == nil)  // baseline
            f.set(risen)
            f.setTime(1)
            #expect(gate.check() == .swapping)  // the counter rose at t=1
            f.setTime(5)
            #expect(gate.check() == .swapping)
            f.setTime(9)
            #expect(gate.check() == .swapping)
            f.setTime(11.5)
            #expect(gate.check() == nil)  // quiet for 10 s
            f.setTime(20)
            #expect(gate.check() == nil)
            let lines = f.logs.lines
            try #require(lines.count == 2, "logged: \(lines)")
            Self.expectLine(lines[0], names: .swapping, reading: risen)
        }
    }
}
