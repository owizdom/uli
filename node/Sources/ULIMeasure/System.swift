// System-wide readings for each sample: memory, swap, pressure, CPU and GPU load.
// Design: docs/design/0002-measurement-and-evidence.md, amendments 4 to 7 (2026-10-28).
// Live readers use system calls only, so a sample never spawns a process.

import Foundation
import IOKit

/// Cumulative CPU tick counters from `host_statistics(HOST_CPU_LOAD_INFO)`.
public struct CPUTicks: Equatable, Sendable {
    public var user: UInt64
    public var system: UInt64
    public var idle: UInt64
    public var nice: UInt64
    public init(user: UInt64, system: UInt64, idle: UInt64, nice: UInt64) {
        self.user = user
        self.system = system
        self.idle = idle
        self.nice = nice
    }
}

/// Virtual-memory counters from `host_statistics64(HOST_VM_INFO64)`, bytes for sizes and
/// cumulative page counts for swapins and swapouts.
public struct VMSnapshot: Equatable, Sendable {
    public var freeBytes: Int
    /// Memory the system can hand out without swapping: free, inactive, speculative and
    /// purgeable pages. Nil when a snapshot was built without it.
    public var availableBytes: Int?
    public var compressedBytes: Int
    public var wiredBytes: Int
    public var swapins: Int
    public var swapouts: Int
    public init(
        freeBytes: Int, compressedBytes: Int, wiredBytes: Int, swapins: Int, swapouts: Int,
        availableBytes: Int? = nil
    ) {
        self.freeBytes = freeBytes
        self.availableBytes = availableBytes
        self.compressedBytes = compressedBytes
        self.wiredBytes = wiredBytes
        self.swapins = swapins
        self.swapouts = swapouts
    }
}

public enum SystemProbe {
    // MARK: Pure parts

    /// Busy share (user + system + nice) of the ticks elapsed between two readings.
    /// Nil when no tick elapsed or a counter went backwards.
    public static func cpuBusy(from a: CPUTicks, to b: CPUTicks) -> Double? {
        guard b.user >= a.user, b.system >= a.system, b.idle >= a.idle, b.nice >= a.nice else { return nil }
        let busy = (b.user - a.user) + (b.system - a.system) + (b.nice - a.nice)
        let total = busy + (b.idle - a.idle)
        guard total > 0 else { return nil }
        return Double(busy) / Double(total)
    }

    /// `kern.memorystatus_vm_pressure_level` is 1 (normal), 2 (warning) or 4 (critical).
    public static func pressureLevel(_ raw: Int) -> Int? {
        [1, 2, 4].contains(raw) ? raw : nil
    }

    /// "Device Utilization %" from an AGX `PerformanceStatistics` dictionary, 0 to 100.
    public static func gpuUtilization(performanceStatistics: [String: Any]) -> Double? {
        guard let n = performanceStatistics["Device Utilization %"] as? NSNumber else { return nil }
        let v = n.doubleValue
        return (v >= 0 && v <= 100) ? v : nil
    }

    // MARK: Live readers

    public static func vmSnapshot() -> VMSnapshot? {
        var info = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        var pageSize: vm_size_t = 0
        guard host_page_size(mach_host_self(), &pageSize) == KERN_SUCCESS, pageSize > 0 else { return nil }
        let page = Int(pageSize)
        return VMSnapshot(
            freeBytes: Int(info.free_count) * page,
            compressedBytes: Int(info.compressor_page_count) * page,
            wiredBytes: Int(info.wire_count) * page,
            swapins: Int(info.swapins), swapouts: Int(info.swapouts),
            availableBytes: (Int(info.free_count) + Int(info.inactive_count)
                + Int(info.speculative_count) + Int(info.purgeable_count)) * page)
    }

    public static func memoryPressure() -> Int? {
        var level: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 else { return nil }
        return pressureLevel(Int(level))
    }

    public static func swapUsedBytes() -> Int? {
        var usage = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &usage, &size, nil, 0) == 0 else { return nil }
        return Int(usage.xsu_used)
    }

    public static func cpuTicks() -> CPUTicks? {
        var info = host_cpu_load_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<host_cpu_load_info_data_t>.size / MemoryLayout<integer_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        let t = info.cpu_ticks
        return CPUTicks(
            user: UInt64(t.0), system: UInt64(t.1), idle: UInt64(t.2), nice: UInt64(t.3))
    }

    /// GPU device utilization in percent from the IOKit registry; nil when not readable.
    public static func gpuUtilization() -> Double? {
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"))
        guard service != 0 else { return nil }
        defer { IOObjectRelease(service) }
        guard
            let prop = IORegistryEntryCreateCFProperty(
                service, "PerformanceStatistics" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue(),
            let stats = prop as? [String: Any]
        else { return nil }
        return gpuUtilization(performanceStatistics: stats)
    }
}

/// System-wide summary over a list of samples. Each statistic skips samples lacking its field.
/// Medians are nearest rank, as `Stats` computes them.
public struct SystemSummary: Equatable, Sendable {
    public var freeMinBytes: Int?
    public var freeMedianBytes: Int?
    public var freeMaxBytes: Int?
    public var memoryPressureMax: Int?
    /// Swapouts counted by the kernel between the first and last sample carrying the field.
    public var swapouts: Int?
    public var cpuBusyMedian: Double?
    public var cpuBusyMax: Double?
    public var gpuUtilizationMedian: Double?
    public var gpuUtilizationMax: Double?

    public static func of(_ samples: [Sample]) -> SystemSummary {
        let free = samples.compactMap(\.sysFreeBytes)
        let swapouts = samples.compactMap(\.sysSwapouts)
        let cpu = samples.compactMap(\.sysCPUBusy)
        let gpu = samples.compactMap(\.gpuUtilization)
        return SystemSummary(
            freeMinBytes: free.min(),
            freeMedianBytes: Stats(values: free.map(Double.init)).p50.map { Int($0) },
            freeMaxBytes: free.max(),
            memoryPressureMax: samples.compactMap(\.sysMemoryPressure).max(),
            swapouts: (swapouts.first != nil && swapouts.last != nil) ? swapouts.last! - swapouts.first! : nil,
            cpuBusyMedian: Stats(values: cpu).p50, cpuBusyMax: cpu.max(),
            gpuUtilizationMedian: Stats(values: gpu).p50, gpuUtilizationMax: gpu.max())
    }

    /// The summary of the samples with `from <= tSeconds <= to`, except that swap-outs count from
    /// the last sample before `from` that carries the field, so swap-outs at a window's leading
    /// edge belong to it and adjacent windows count each swap-out once (review finding R1).
    public static func window(_ samples: [Sample], from lo: Double, to hi: Double) -> SystemSummary {
        let inside = samples.filter { $0.tSeconds >= lo && $0.tSeconds <= hi }
        var summary = of(inside)
        guard let last = inside.last(where: { $0.sysSwapouts != nil })?.sysSwapouts else {
            summary.swapouts = nil
            return summary
        }
        let before = samples.last(where: { $0.tSeconds < lo && $0.sysSwapouts != nil })?.sysSwapouts
        let first = before ?? inside.first(where: { $0.sysSwapouts != nil })!.sysSwapouts!
        summary.swapouts = last - first
        return summary
    }

    public var json: JSONNode {
        func i(_ v: Int?) -> JSONNode { v.map { .int($0) } ?? .null }
        return .object([
            "free_min_bytes": i(freeMinBytes), "free_median_bytes": i(freeMedianBytes),
            "free_max_bytes": i(freeMaxBytes), "memory_pressure_max": i(memoryPressureMax),
            "swapouts_pages": i(swapouts),
            "cpu_busy_median": .opt(cpuBusyMedian), "cpu_busy_max": .opt(cpuBusyMax),
            "gpu_utilization_median": .opt(gpuUtilizationMedian), "gpu_utilization_max": .opt(gpuUtilizationMax),
        ])
    }
}
