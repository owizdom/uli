// Design 0004 section 11.3, N31: the training gate with injected readings (track T7).
//
// Note: TrainingGate.check() is a fatalError stub, so running this suite before the gate is
// implemented stops the process instead of failing a test.

import Foundation
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("TrainingGate")
    struct TrainingGateTests {
        /// A gate whose readings and clock the test sets.
        final class Fixture: @unchecked Sendable {
            let lock = NSLock()
            private var reading: TrainingGate.Reading
            private var time = 0.0
            init(_ reading: TrainingGate.Reading) { self.reading = reading }
            func set(_ r: TrainingGate.Reading) { lock.withLock { reading = r } }
            func setTime(_ t: Double) { lock.withLock { time = t } }
            func gate() -> TrainingGate {
                TrainingGate(
                    now: { [self] in lock.withLock { time } },
                    read: { [self] in lock.withLock { reading } })
            }
        }

        static let healthy = TrainingGate.Reading(
            mlxActive: 0, mlxLimit: 12_000_000_000, pressure: 1, freeBytes: 4 << 30, swapouts: 0)

        static func reading(
            active: Int = 0, limit: Int = 12_000_000_000, pressure: Int? = 1,
            free: Int? = 4 << 30, swapouts: Int? = 0
        ) -> TrainingGate.Reading {
            .init(
                mlxActive: active, mlxLimit: limit, pressure: pressure, freeBytes: free,
                swapouts: swapouts)
        }

        @Test("N31_mlxHeadroomRefusesWhenActivePlusHeadroomReachesTheLimit")
        func n31Headroom() {
            let f = Fixture(Self.reading(active: 10_000_000_000, limit: 11_000_000_000))
            #expect(f.gate().check() == .mlxHeadroom)
        }

        @Test("N31_pressureWarningAndCriticalRefuse")
        func n31Pressure() {
            let warning = Fixture(Self.reading(pressure: 2))
            #expect(warning.gate().check() == .pressure)
            let critical = Fixture(Self.reading(pressure: 4))
            #expect(critical.gate().check() == .pressure)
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
        }
    }
}
