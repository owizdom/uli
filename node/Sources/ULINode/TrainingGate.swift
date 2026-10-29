// Track C2 stub. Design 0004 section 7.1; implementers replace bodies, never signatures.

import Foundation

public final class TrainingGate: @unchecked Sendable {
    public enum Reason: String, Sendable, CaseIterable {
        case mlxHeadroom, pressure, lowFree, swapping, unreadable
    }

    public struct Reading: Sendable {
        public var mlxActive: Int, mlxLimit: Int
        public var pressure: Int?, freeBytes: Int?, swapouts: Int?

        public init(
            mlxActive: Int, mlxLimit: Int,
            pressure: Int? = nil, freeBytes: Int? = nil, swapouts: Int? = nil
        ) {
            self.mlxActive = mlxActive
            self.mlxLimit = mlxLimit
            self.pressure = pressure
            self.freeBytes = freeBytes
            self.swapouts = swapouts
        }
    }

    public init(
        headroomBytes: Int = Scheduler.defaultHeadroomBytes,
        minFreeBytes: Int = 1 << 30, swapQuietSeconds: Double = 10,
        now: @escaping @Sendable () -> Double,
        read: @escaping @Sendable () -> Reading
    ) {}

    public static func live() -> TrainingGate {
        // Stub: a gate that refuses (see `check`); track F14 reads the system probes.
        TrainingGate(now: { 0 }, read: { Reading(mlxActive: 0, mlxLimit: 0) })
    }

    public func check() -> Reason? {
        // Stub refuses instead of crashing, so the red run fails on expectations (track F14).
        .unreadable
    }
}
