// The 500 ms sampler, event log and validity rules (design 0002, rules 3 and bundle layout).

import Foundation
import MLX

public struct Sample: Codable, Equatable, Sendable {
    /// Seconds since the sampler started.
    public var tSeconds: Double
    public var mlxActive: Int
    public var mlxPeak: Int
    public var mlxCache: Int
    public var residentBytes: Int
    public var thermalState: String
    public var powerSource: String
    // System-wide readings (amendments 4 to 7, 2026-10-28). Absent in older bundles and omitted
    // from the JSON line when nil. Swap and page counts are bytes or cumulative pages as named.
    public var sysFreeBytes: Int?
    public var sysCompressedBytes: Int?
    public var sysWiredBytes: Int?
    public var sysSwapins: Int?
    public var sysSwapouts: Int?
    public var sysSwapUsedBytes: Int?
    /// 1 normal, 2 warning, 4 critical.
    public var sysMemoryPressure: Int?
    /// Busy share of CPU ticks since the previous sample, 0 to 1.
    public var sysCPUBusy: Double?
    /// GPU device utilization, percent.
    public var gpuUtilization: Double?

    public init(
        tSeconds: Double, mlxActive: Int, mlxPeak: Int, mlxCache: Int, residentBytes: Int,
        thermalState: String, powerSource: String,
        sysFreeBytes: Int? = nil, sysCompressedBytes: Int? = nil, sysWiredBytes: Int? = nil,
        sysSwapins: Int? = nil, sysSwapouts: Int? = nil, sysSwapUsedBytes: Int? = nil,
        sysMemoryPressure: Int? = nil, sysCPUBusy: Double? = nil, gpuUtilization: Double? = nil
    ) {
        self.tSeconds = tSeconds
        self.mlxActive = mlxActive
        self.mlxPeak = mlxPeak
        self.mlxCache = mlxCache
        self.residentBytes = residentBytes
        self.thermalState = thermalState
        self.powerSource = powerSource
        self.sysFreeBytes = sysFreeBytes
        self.sysCompressedBytes = sysCompressedBytes
        self.sysWiredBytes = sysWiredBytes
        self.sysSwapins = sysSwapins
        self.sysSwapouts = sysSwapouts
        self.sysSwapUsedBytes = sysSwapUsedBytes
        self.sysMemoryPressure = sysMemoryPressure
        self.sysCPUBusy = sysCPUBusy
        self.gpuUtilization = gpuUtilization
    }
}

public struct SamplerGap: Codable, Equatable, Sendable {
    public var start: Double
    public var end: Double
    public var length: Double { end - start }
    public init(start: Double, end: Double) {
        self.start = start
        self.end = end
    }
}

public enum SamplerGaps {
    /// Consecutive time stamps further apart than `threshold` seconds. Exactly `threshold` is not a gap.
    public static func find(times: [Double], threshold: Double = 1.0) -> [SamplerGap] {
        zip(times, times.dropFirst()).compactMap { a, b in
            b - a > threshold ? SamplerGap(start: a, end: b) : nil
        }
    }
}

public struct SamplerResult: Sendable {
    public var samples: [Sample]
    public var gaps: [SamplerGap]
}

/// Samples on its own thread every `intervalSeconds`, on a fixed schedule (no drift).
public final class Sampler: @unchecked Sendable {
    public let intervalSeconds: Double
    private let source: @Sendable () -> Sample
    private let lock = NSLock()
    private var samples: [Sample] = []
    private var stopFlag = false
    private var startNanos: UInt64 = 0
    private let finished = DispatchSemaphore(value: 0)
    private var running = false

    public init(intervalSeconds: Double = 0.5, source: @escaping @Sendable () -> Sample) {
        self.intervalSeconds = intervalSeconds
        self.source = source
    }

    /// The default source: MLX memory, resident memory, thermal state and power source.
    public static func memorySource() -> @Sendable () -> Sample {
        // `pmset` costs a process spawn, so the power source is re-read every 10 s only.
        let cache = PowerCache()
        let cpu = CPUCache()
        return {
            let vm = SystemProbe.vmSnapshot()
            return Sample(
                tSeconds: 0, mlxActive: Memory.activeMemory, mlxPeak: Memory.peakMemory,
                mlxCache: Memory.cacheMemory, residentBytes: residentBytes(),
                thermalState: MachineProbe.thermalString(ProcessInfo.processInfo.thermalState),
                powerSource: cache.value(),
                sysFreeBytes: vm?.freeBytes, sysCompressedBytes: vm?.compressedBytes,
                sysWiredBytes: vm?.wiredBytes, sysSwapins: vm?.swapins, sysSwapouts: vm?.swapouts,
                sysSwapUsedBytes: SystemProbe.swapUsedBytes(),
                sysMemoryPressure: SystemProbe.memoryPressure(),
                sysCPUBusy: cpu.busySinceLast(), gpuUtilization: SystemProbe.gpuUtilization())
        }
    }

    /// Keeps the previous tick reading so the busy share is the delta since the last sample.
    private final class CPUCache: @unchecked Sendable {
        private let lock = NSLock()
        private var previous: CPUTicks?
        func busySinceLast() -> Double? {
            lock.lock()
            defer { lock.unlock() }
            guard let now = SystemProbe.cpuTicks() else { return nil }
            defer { previous = now }
            return previous.flatMap { SystemProbe.cpuBusy(from: $0, to: now) }
        }
    }

    private final class PowerCache: @unchecked Sendable {
        private let lock = NSLock()
        private var last = "unknown"
        private var readAt: UInt64 = 0
        func value() -> String {
            lock.lock()
            defer { lock.unlock() }
            let now = DispatchTime.now().uptimeNanoseconds
            if readAt == 0 || now - readAt > 10_000_000_000 {
                last = (try? MachineProbe.powerSource()) ?? "unknown"
                readAt = now
            }
            return last
        }
    }

    public static func residentBytes() -> Int {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Int(info.resident_size) : 0
    }

    /// Uptime nanoseconds at `start()`, to map event times onto sample times.
    public var startUptimeNanos: UInt64 { lock.withLock { startNanos } }

    /// Samples taken so far, without stopping.
    public func currentSamples() -> [Sample] { lock.withLock { samples } }

    private func now() -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - startNanos) / 1e9
    }

    public func start() {
        lock.lock()
        guard !running else { lock.unlock(); return }
        running = true
        stopFlag = false
        startNanos = DispatchTime.now().uptimeNanoseconds
        lock.unlock()
        let thread = Thread { [self] in
            var n = 0
            while true {
                var s = source()
                s.tSeconds = now()
                lock.lock()
                if stopFlag { lock.unlock(); break }
                samples.append(s)
                lock.unlock()
                n += 1
                let wait = Double(n) * intervalSeconds - now()
                if wait > 0 { Thread.sleep(forTimeInterval: wait) }
                lock.lock()
                let stop = stopFlag
                lock.unlock()
                if stop { break }
            }
            finished.signal()
        }
        thread.name = "uli.sampler"
        thread.start()
    }

    /// Stops the thread and returns every sample plus the gaps above 1 s, counting the
    /// time from the last sample to the stop call.
    public func stop() -> SamplerResult {
        lock.lock()
        stopFlag = true
        let wasRunning = running
        lock.unlock()
        if wasRunning { finished.wait() }
        lock.lock()
        defer { lock.unlock() }
        running = false
        let end = now()
        let times = samples.map(\.tSeconds) + (samples.isEmpty ? [] : [end])
        return SamplerResult(samples: samples, gaps: SamplerGaps.find(times: times))
    }
}

// MARK: - Events

public struct Event: Codable, Equatable, Sendable {
    /// `DispatchTime` uptime nanoseconds, the same clock the scheduler reports.
    public var tNanos: UInt64
    /// `request_submitted`, `first_token`, `request_finished`, `request_failed`,
    /// `micro_step_start`, `micro_step_end`, or a run-specific marker.
    public var kind: String
    public var id: UInt64?
    public var adapter: String?
    public var values: [String: Double]?
    /// Why the training gate refused (`gate_skip` events); nil elsewhere.
    public var reason: String?

    public init(
        tNanos: UInt64, kind: String, id: UInt64? = nil, adapter: String? = nil, values: [String: Double]? = nil,
        reason: String? = nil
    ) {
        self.reason = reason
        self.tNanos = tNanos
        self.kind = kind
        self.id = id
        self.adapter = adapter
        self.values = values
    }
}

public final class EventLog: @unchecked Sendable {
    private let lock = NSLock()
    private var events: [Event] = []
    public init() {}

    public func append(_ e: Event) { lock.withLock { events.append(e) } }

    public func append(
        _ kind: String, id: UInt64? = nil, adapter: String? = nil, values: [String: Double]? = nil,
        at nanos: UInt64 = DispatchTime.now().uptimeNanoseconds
    ) {
        append(Event(tNanos: nanos, kind: kind, id: id, adapter: adapter, values: values))
    }

    public var all: [Event] { lock.withLock { events.sorted { $0.tNanos < $1.tNanos } } }
}

// MARK: - Validity

public struct ValidityReport: Codable, Equatable, Sendable {
    public var valid: Bool
    public var reasons: [String]
    public var samplerGaps: Int
    public var maxGapSeconds: Double
    public var missingEvents: [String]

    public init(valid: Bool, reasons: [String], samplerGaps: Int, maxGapSeconds: Double, missingEvents: [String]) {
        self.valid = valid
        self.reasons = reasons
        self.samplerGaps = samplerGaps
        self.maxGapSeconds = maxGapSeconds
        self.missingEvents = missingEvents
    }
}

public enum Validity {
    /// Descriptions of events that should exist and do not: every submitted request needs
    /// a terminal event (`request_finished` or `request_failed`) and a finished one also
    /// needs `first_token`; every `micro_step_start` needs a `micro_step_end` with the same id.
    public static func missingEvents(_ events: [Event]) -> [String] {
        var missing: [String] = []
        var byId: [UInt64: Set<String>] = [:]
        var stepStarts: Set<UInt64> = []
        var stepEnds: Set<UInt64> = []
        for e in events {
            guard let id = e.id else { continue }
            switch e.kind {
            case "micro_step_start": stepStarts.insert(id)
            case "micro_step_end": stepEnds.insert(id)
            default: byId[id, default: []].insert(e.kind)
            }
        }
        for (id, kinds) in byId.sorted(by: { $0.key < $1.key }) where kinds.contains("request_submitted") {
            if !kinds.contains("request_finished") && !kinds.contains("request_failed") {
                missing.append("request \(id): no request_finished")
            } else if kinds.contains("request_finished") && !kinds.contains("first_token") {
                missing.append("request \(id): no first_token")
            }
        }
        for id in stepStarts.subtracting(stepEnds).sorted() { missing.append("micro-step \(id): no micro_step_end") }
        return missing
    }

    /// `engine` is the EngineV2 counters at the end of the run, nil on `m0`: a run with any
    /// untargeted forward or packed prefill group cannot back a claim (design 0004 section 8.2).
    public static func evaluate(
        samples: [Sample], gaps: [SamplerGap], events: [Event], engine: EngineCounters? = nil
    ) -> ValidityReport {
        let missing = missingEvents(events)
        var reasons: [String] = []
        if let engine {
            if engine.untargetedForwards > 0 {
                reasons.append("untargeted forwards: \(engine.untargetedForwards)")
            }
            if engine.packedPrefillGroups > 0 {
                reasons.append("packed prefill groups: \(engine.packedPrefillGroups)")
            }
        }
        if !gaps.isEmpty {
            reasons.append("sampler gaps above 1 s: \(gaps.count)")
        }
        if !missing.isEmpty { reasons.append("missing events: \(missing.count)") }
        return ValidityReport(
            valid: reasons.isEmpty, reasons: reasons, samplerGaps: gaps.count,
            maxGapSeconds: gaps.map(\.length).max() ?? 0, missingEvents: missing)
    }
}
