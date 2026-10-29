// Design 0004 section 7.1: the gate every training piece passes. Track F14.

import Foundation
import MLX
import ULIMeasure

/// Decides before every training piece whether the machine can afford it. `check()` returns
/// nil (train) or the first reason that refuses. Serving is never gated.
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

    private let headroomBytes: Int
    private let minFreeBytes: Int
    private let swapQuietSeconds: Double
    private let now: @Sendable () -> Double
    private let read: @Sendable () -> Reading

    private let lock = NSLock()
    private var lastSwapouts: Int?
    private var lastRiseAt: Double?

    public init(
        headroomBytes: Int = Scheduler.defaultHeadroomBytes,
        minFreeBytes: Int = 1 << 30, swapQuietSeconds: Double = 10,
        now: @escaping @Sendable () -> Double,
        read: @escaping @Sendable () -> Reading
    ) {
        self.headroomBytes = headroomBytes
        self.minFreeBytes = minFreeBytes
        self.swapQuietSeconds = swapQuietSeconds
        self.now = now
        self.read = read
    }

    /// The gate on this machine: MLX's counters and `SystemProbe`'s readers. The free-memory
    /// floor is off (`minFreeBytes` 0): macOS "free" excludes reclaimable cache and sat under
    /// 1 GiB on a healthy Mac with the base resident. Headroom, pressure and swap-outs still gate.
    public static func live() -> TrainingGate {
        TrainingGate(
            minFreeBytes: 0,
            now: { ProcessInfo.processInfo.systemUptime },
            read: {
                let vm = SystemProbe.vmSnapshot()
                return Reading(
                    mlxActive: Memory.activeMemory, mlxLimit: Memory.memoryLimit,
                    pressure: SystemProbe.memoryPressure(), freeBytes: vm?.freeBytes,
                    swapouts: vm?.swapouts)
            })
    }

    /// Reads the machine once. The swap-out counter is tracked on every call, so a rise is
    /// seen even when an earlier reason refused first.
    public func check() -> Reason? {
        let reading = read()
        let at = now()
        let recentSwap: Bool = lock.withLock {
            if let swapouts = reading.swapouts {
                if let previous = lastSwapouts, swapouts > previous { lastRiseAt = at }
                lastSwapouts = swapouts
            }
            if let rise = lastRiseAt { return at - rise < swapQuietSeconds }
            return false
        }
        if reading.mlxActive + headroomBytes >= reading.mlxLimit { return .mlxHeadroom }
        guard let pressure = reading.pressure, let free = reading.freeBytes,
            reading.swapouts != nil
        else { return .unreadable }
        if pressure != 1 { return .pressure }
        if free < minFreeBytes { return .lowFree }
        if recentSwap { return .swapping }
        return nil
    }
}
