// Design 0004 section 7.1: the gate every training piece passes.

import Foundation
import MLX
import ULIMeasure

/// Decides before every training piece whether the machine can afford it. `check()` returns
/// nil (train) or the first reason that refuses. Serving is never gated.
public final class TrainingGate: @unchecked Sendable {
    public enum Reason: String, Sendable, CaseIterable {
        case mlxHeadroom, criticalPressure, warningLowAvailable, lowFree, swapping, unreadable
    }

    public struct Reading: Sendable {
        public var mlxActive: Int, mlxLimit: Int
        public var pressure: Int?, freeBytes: Int?, availableBytes: Int?, swapouts: Int?
        public var physicalBytes: Int

        /// `availableBytes` is memory the system can hand out without swapping: free, inactive,
        /// speculative and purgeable pages.
        public init(
            mlxActive: Int, mlxLimit: Int,
            pressure: Int? = nil, freeBytes: Int? = nil, availableBytes: Int? = nil,
            swapouts: Int? = nil, physicalBytes: Int = 0
        ) {
            self.mlxActive = mlxActive
            self.mlxLimit = mlxLimit
            self.pressure = pressure
            self.freeBytes = freeBytes
            self.availableBytes = availableBytes
            self.swapouts = swapouts
            self.physicalBytes = physicalBytes
        }
    }

    private let headroomBytes: Int
    private let minFreeBytes: Int
    private let swapQuietSeconds: Double
    private let minAvailableFractionOnWarning: Double
    private let now: @Sendable () -> Double
    private let read: @Sendable () -> Reading
    private let log: @Sendable (String) -> Void

    private let lock = NSLock()
    private var lastSwapouts: Int?
    private var lastRiseAt: Double?
    private var lastRefusal: Reason?

    public init(
        headroomBytes: Int = Scheduler.defaultHeadroomBytes,
        minFreeBytes: Int = 1 << 30, swapQuietSeconds: Double = 10,
        minAvailableFractionOnWarning: Double = 0.20,
        now: @escaping @Sendable () -> Double,
        read: @escaping @Sendable () -> Reading,
        log: @escaping @Sendable (String) -> Void = { _ in }
    ) {
        self.minAvailableFractionOnWarning = minAvailableFractionOnWarning
        self.log = log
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
                    availableBytes: vm?.availableBytes, swapouts: vm?.swapouts,
                    physicalBytes: Int(clamping: ProcessInfo.processInfo.physicalMemory))
            },
            log: { line in
                FileHandle.standardError.write(Data((line + "\n").utf8))
            })
    }

    /// Reads the machine once, logging a line when the verdict changes. The swap-out counter is tracked on every call, so a rise is
    /// seen even when an earlier reason refused first.
    public func check() -> Reason? {
        let reading = read()
        let verdict = decide(reading)
        let line: String? = lock.withLock {
            guard verdict != lastRefusal else { return nil }
            lastRefusal = verdict
            if let verdict { return "TrainingGate: refusing training: \(verdict.rawValue) \(Self.describe(reading))" }
            return "TrainingGate: training allowed again \(Self.describe(reading))"
        }
        if let line { log(line) }
        return verdict
    }

    private static func describe(_ r: Reading) -> String {
        func v(_ x: Int?) -> String { x.map(String.init) ?? "nil" }
        return "mlxActive=\(r.mlxActive) mlxLimit=\(r.mlxLimit) pressure=\(v(r.pressure)) "
            + "freeBytes=\(v(r.freeBytes)) availableBytes=\(v(r.availableBytes)) "
            + "swapouts=\(v(r.swapouts)) physicalBytes=\(r.physicalBytes)"
    }

    private func decide(_ reading: Reading) -> Reason? {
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
        if pressure >= 4 { return .criticalPressure }
        if pressure != 1 {
            guard let available = reading.availableBytes else { return .unreadable }
            if Double(available) < minAvailableFractionOnWarning * Double(reading.physicalBytes) {
                return .warningLowAvailable
            }
        }
        if free < minFreeBytes { return .lowFree }
        if recentSwap { return .swapping }
        return nil
    }
}
