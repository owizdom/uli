// EngineV2 evidence (design 0004 sections 8.1 and 8.2): counters, per-arm summary, idle fraction,
// the gate_skip and idle events, the engine config record and the A1e bit comparison.
// No model dependency: the bench reads the node's counters and passes plain values in.

import Foundation

// MARK: - Counters and arm summary

/// The node's cumulative EngineV2 counters at one moment.
public struct EngineCounters: Equatable, Sendable {
    public var idleCalls: Int
    public var piecesRun: Int
    public var untargetedForwards: Int
    public var packedPrefillGroups: Int
    /// Gate refusals by reason name, cumulative.
    public var skips: [String: Int]

    public init(
        idleCalls: Int = 0, piecesRun: Int = 0, untargetedForwards: Int = 0, packedPrefillGroups: Int = 0,
        skips: [String: Int] = [:]
    ) {
        self.idleCalls = idleCalls
        self.piecesRun = piecesRun
        self.untargetedForwards = untargetedForwards
        self.packedPrefillGroups = packedPrefillGroups
        self.skips = skips
    }

    public var totalSkips: Int { skips.values.reduce(0, +) }
}

/// Per-arm `summary.json` entry: idle calls, pieces run, skips by reason, idle fraction,
/// `untargetedForwardCount` and packed prefill groups.
public struct EngineArmSummary: Equatable, Sendable {
    public var idleCalls: Int
    public var piecesRun: Int
    public var skipsByReason: [String: Int]
    public var idleFraction: Double
    public var untargetedForwardCount: Int
    public var packedPrefillGroups: Int

    /// Idle calls, pieces and skips are the change from `start` to `end`. The untargeted and
    /// packed counts are the cumulative values at `end`, because one anywhere in the run
    /// invalidates it.
    public static func between(start: EngineCounters, end: EngineCounters, idleFraction: Double) -> EngineArmSummary {
        var skips: [String: Int] = [:]
        for (reason, n) in end.skips { skips[reason] = n - (start.skips[reason] ?? 0) }
        return EngineArmSummary(
            idleCalls: end.idleCalls - start.idleCalls, piecesRun: end.piecesRun - start.piecesRun,
            skipsByReason: skips, idleFraction: idleFraction,
            untargetedForwardCount: end.untargetedForwards, packedPrefillGroups: end.packedPrefillGroups)
    }

    public var json: JSONNode {
        .object([
            "idle_calls": .int(idleCalls), "pieces_run": .int(piecesRun),
            "skips_by_reason": .object(skipsByReason.mapValues { .int($0) }),
            "idle_fraction": .number(idleFraction),
            "untargeted_forward_count": .int(untargetedForwardCount),
            "packed_prefill_groups": .int(packedPrefillGroups),
        ])
    }
}

public enum IdleFraction {
    /// Share of `[windowStart, windowEnd]` during which no interval is open. Intervals are
    /// request lifetimes in the same clock as the window; overlaps count once and parts outside
    /// the window are dropped. An empty window returns 0.
    public static func compute(
        intervals: [(start: UInt64, end: UInt64)], windowStart: UInt64, windowEnd: UInt64
    ) -> Double {
        guard windowEnd > windowStart else { return 0 }
        let clipped = intervals.compactMap { iv -> (UInt64, UInt64)? in
            let lo = max(iv.start, windowStart), hi = min(iv.end, windowEnd)
            return hi > lo ? (lo, hi) : nil
        }.sorted { $0.0 < $1.0 }
        var busy: UInt64 = 0
        var cursor = windowStart
        for (lo, hi) in clipped {
            let from = max(lo, cursor)
            if hi > from { busy += hi - from; cursor = hi }
        }
        return 1 - Double(busy) / Double(windowEnd - windowStart)
    }
}

// MARK: - Events

/// Turns successive counter readings into the `gate_skip` and `idle` events: one `gate_skip` per
/// change of refusal reason, one `idle` per second at most.
public struct EngineEventDeriver: Sendable {
    private var previous = EngineCounters()
    private var lastReason: String?
    private var lastIdleEmit: UInt64?
    private var idleBase = EngineCounters()

    public init() {}

    public mutating func observe(at t: UInt64, _ now: EngineCounters) -> [Event] {
        var out: [Event] = []
        // The reason with the largest rise since the last reading; ties go to the earlier name.
        var rises: [(String, Int)] = []
        for (reason, n) in now.skips {
            let rise = n - (previous.skips[reason] ?? 0)
            if rise > 0 { rises.append((reason, rise)) }
        }
        if let top = rises.sorted(by: { $0.1 != $1.1 ? $0.1 > $1.1 : $0.0 < $1.0 }).first {
            if top.0 != lastReason {
                out.append(
                    Event(
                        tNanos: t, kind: "gate_skip",
                        values: [
                            "skips_total": Double(now.skips[top.0] ?? 0), "idle_calls": Double(now.idleCalls),
                            "pieces_run": Double(now.piecesRun),
                        ], reason: top.0))
            }
            lastReason = top.0
        } else if now.piecesRun > previous.piecesRun {
            // A piece ran with no refusal since the last reading: the refusal cleared.
            lastReason = nil
        }
        let due = lastIdleEmit.map { t >= $0 + 1_000_000_000 } ?? true
        let changed =
            now.idleCalls != idleBase.idleCalls || now.piecesRun != idleBase.piecesRun
            || now.totalSkips != idleBase.totalSkips
        if due && changed {
            out.append(
                Event(
                    tNanos: t, kind: "idle",
                    values: [
                        "idle_calls": Double(now.idleCalls - idleBase.idleCalls),
                        "pieces_run": Double(now.piecesRun - idleBase.piecesRun),
                        "skips": Double(now.totalSkips - idleBase.totalSkips),
                    ]))
            lastIdleEmit = t
            idleBase = now
        }
        previous = now
        return out
    }
}

// MARK: - Engine config

/// `metadata.json` `engineConfig` (design 0004 section 8.2).
public struct EngineConfigRecord: Equatable, Sendable {
    public var backend: String
    public var kvBytes: Int
    public var kvDType: String
    public var maxConcurrentRequests: Int
    public var prefillChunkSize: Int
    public var maxPrefillRowsPerStep: Int
    public var prefixCache: Bool
    public var mtpInactiveReason: String
    public var maxAdaptersPerBatch: Int
    /// The training gate's thresholds.
    public var gate: [String: JSONNode]

    public init(
        backend: String, kvBytes: Int, kvDType: String, maxConcurrentRequests: Int, prefillChunkSize: Int,
        maxPrefillRowsPerStep: Int, prefixCache: Bool, mtpInactiveReason: String, maxAdaptersPerBatch: Int,
        gate: [String: JSONNode]
    ) {
        self.backend = backend
        self.kvBytes = kvBytes
        self.kvDType = kvDType
        self.maxConcurrentRequests = maxConcurrentRequests
        self.prefillChunkSize = prefillChunkSize
        self.maxPrefillRowsPerStep = maxPrefillRowsPerStep
        self.prefixCache = prefixCache
        self.mtpInactiveReason = mtpInactiveReason
        self.maxAdaptersPerBatch = maxAdaptersPerBatch
        self.gate = gate
    }

    /// The `engineConfig` object of `metadata.json`.
    public var fields: [String: JSONNode] {
        [
            "backend": .string(backend), "kvBytes": .int(kvBytes), "kvDType": .string(kvDType),
            "maxConcurrentRequests": .int(maxConcurrentRequests), "prefillChunkSize": .int(prefillChunkSize),
            "maxPrefillRowsPerStep": .int(maxPrefillRowsPerStep),
            "prefixCache": .string(prefixCache ? "on" : "off"),
            "mtpInactiveReason": .string(mtpInactiveReason), "maxAdaptersPerBatch": .int(maxAdaptersPerBatch),
            "gate": .object(gate),
        ]
    }
}

extension EngineConfigRecord {
    public var json: JSONNode { .object(fields) }

    /// The `gate` entry for a run whose training gate checks MLX headroom alone: it names the
    /// policy and carries no pressure, free-memory or swap threshold, because none is applied.
    public static func headroomOnlyGate(headroomBytes: Int) -> [String: JSONNode] {
        ["policy": .string("mlx-headroom-only"), "headroomBytes": .int(headroomBytes)]
    }
}

// MARK: - A1e: bit-for-bit comparison

/// One adapter array as plain values: shape, dtype name and the IEEE bit pattern of every
/// element widened to float32.
public struct ArraySnapshot: Equatable, Sendable {
    public var shape: [Int]
    public var dtype: String
    public var bits: [UInt32]
    public init(shape: [Int], dtype: String, bits: [UInt32]) {
        self.shape = shape
        self.dtype = dtype
        self.bits = bits
    }
}

public struct EquivalenceReport: Equatable, Sendable {
    public var stepsCompared: Int
    public var lossCountMismatch: Bool
    /// Indices of micro-steps whose loss bits differ.
    public var lossMismatches: [Int]
    public var arraysCompared: Int
    /// Names of arrays that differ in shape, dtype or any bit, or exist on one side only; sorted.
    public var arrayMismatches: [String]

    public var identical: Bool { !lossCountMismatch && lossMismatches.isEmpty && arrayMismatches.isEmpty }

    public var json: JSONNode {
        .object([
            "identical": .bool(identical), "steps_compared": .int(stepsCompared),
            "loss_count_mismatch": .bool(lossCountMismatch),
            "loss_mismatches": .array(lossMismatches.map { .int($0) }),
            "arrays_compared": .int(arraysCompared),
            "array_mismatches": .array(arrayMismatches.map { .string($0) }),
        ])
    }
}

public enum Equivalence {
    /// Compares two runs' per-step losses and final adapter arrays by bit pattern. NaN equals the
    /// same NaN and negative zero differs from zero.
    public static func compare(
        lossesA: [Float], lossesB: [Float], arraysA: [String: ArraySnapshot], arraysB: [String: ArraySnapshot]
    ) -> EquivalenceReport {
        let n = min(lossesA.count, lossesB.count)
        let lossBad = (0..<n).filter { lossesA[$0].bitPattern != lossesB[$0].bitPattern }
        let names = Set(arraysA.keys).union(arraysB.keys)
        let bad = names.filter { arraysA[$0] == nil || arraysB[$0] == nil || arraysA[$0] != arraysB[$0] }.sorted()
        return EquivalenceReport(
            stepsCompared: n, lossCountMismatch: lossesA.count != lossesB.count, lossMismatches: lossBad,
            arraysCompared: names.count, arrayMismatches: bad)
    }
}
