// Statistics, arrival schedule, verdicts, JSON values and gzip for evidence bundles.
// Design: docs/design/0002-measurement-and-evidence.md. No model dependency.

import Compression
import Foundation

public enum MeasureError: Error, CustomStringConvertible {
    /// A run cannot record its source, model or machine state, so it must not start.
    case cannotRecord(String)
    case io(String)

    public var description: String {
        switch self {
        case .cannotRecord(let m): return "cannot record: \(m)"
        case .io(let m): return "io: \(m)"
        }
    }
}

// MARK: - Statistics

/// Count, p50, p90, p99 and max of a list of values.
///
/// Percentile method: nearest rank. With n sorted values, the p-th percentile
/// is the value at 1-based rank ceil(p/100 * n). It always returns an observed
/// value and never interpolates. An empty list has count 0 and nil fields.
public struct Stats: Codable, Equatable, Sendable {
    public var count: Int
    public var p50: Double?
    public var p90: Double?
    public var p99: Double?
    public var max: Double?

    public init(values: [Double]) {
        let sorted = values.sorted()
        count = sorted.count
        p50 = Stats.percentile(sorted, 50)
        p90 = Stats.percentile(sorted, 90)
        p99 = Stats.percentile(sorted, 99)
        max = sorted.last
    }

    /// `sorted` must be ascending.
    public static func percentile(_ sorted: [Double], _ p: Double) -> Double? {
        guard !sorted.isEmpty else { return nil }
        let rank = Int((p / 100 * Double(sorted.count)).rounded(.up))
        return sorted[Swift.min(Swift.max(rank, 1), sorted.count) - 1]
    }
}

// MARK: - Poisson arrivals

/// SplitMix64: a fixed, documented generator so a seed reproduces a schedule
/// on any machine and any Swift version.
public struct SplitMix64: RandomNumberGenerator {
    var state: UInt64
    public init(seed: UInt64) { state = seed }
    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    /// Uniform in [0, 1) from the top 53 bits.
    public mutating func unit() -> Double { Double(next() >> 11) / 9_007_199_254_740_992.0 }
}

public enum PoissonSchedule {
    /// Arrival offsets in seconds, ascending, all below `durationSeconds`.
    /// Gaps are exponential with mean 1/rate, drawn from `SplitMix64(seed)`.
    public static func arrivals(ratePerSecond: Double, durationSeconds: Double, seed: UInt64) -> [Double] {
        precondition(ratePerSecond > 0)
        var rng = SplitMix64(seed: seed)
        var t = 0.0
        var out: [Double] = []
        while true {
            t += -log(1 - rng.unit()) / ratePerSecond
            if t >= durationSeconds { return out }
            out.append(t)
        }
    }
}

// MARK: - Verdicts

/// One acceptance threshold with the measured value and the outcome.
public struct Verdict: Codable, Equatable, Sendable {
    public var name: String
    public var value: Double?
    public var threshold: Double
    /// `<=` or `>=`: how the value is compared with the threshold.
    public var comparison: String
    public var pass: Bool

    public static func atMost(_ name: String, value: Double?, threshold: Double) -> Verdict {
        Verdict(name: name, value: value, threshold: threshold, comparison: "<=",
                pass: value.map { $0 <= threshold } ?? false)
    }

    /// `limit` is computed from other measurements and may be unknown (nil or not finite, for
    /// example a p99 over no micro-steps). An unknown limit fails the verdict with no value, so the
    /// summary still encodes.
    public static func atMost(_ name: String, value: Double?, limit: Double?) -> Verdict {
        guard let limit, limit.isFinite else {
            return Verdict(name: name, value: nil, threshold: 0, comparison: "<=", pass: false)
        }
        return atMost(name, value: value, threshold: limit)
    }

    public static func atLeast(_ name: String, value: Double?, threshold: Double) -> Verdict {
        Verdict(name: name, value: value, threshold: threshold, comparison: ">=",
                pass: value.map { $0 >= threshold } ?? false)
    }
}

// MARK: - JSON values

public enum JSONNode: Codable, Equatable, Sendable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSONNode])
    case object([String: JSONNode])

    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if c.decodeNil() { self = .null }
        else if let v = try? c.decode(Bool.self) { self = .bool(v) }
        else if let v = try? c.decode(Double.self) { self = .number(v) }
        else if let v = try? c.decode(String.self) { self = .string(v) }
        else if let v = try? c.decode([JSONNode].self) { self = .array(v) }
        else { self = .object(try c.decode([String: JSONNode].self)) }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .null: try c.encodeNil()
        case .bool(let v): try c.encode(v)
        case .number(let v): try c.encode(v)
        case .string(let v): try c.encode(v)
        case .array(let v): try c.encode(v)
        case .object(let v): try c.encode(v)
        }
    }

    public static func int(_ v: Int) -> JSONNode { .number(Double(v)) }
    public static func opt(_ v: Double?) -> JSONNode { v.map(JSONNode.number) ?? .null }
    public static func stats(_ s: Stats) -> JSONNode {
        .object([
            "count": .int(s.count), "p50": .opt(s.p50), "p90": .opt(s.p90),
            "p99": .opt(s.p99), "max": .opt(s.max),
        ])
    }
}

// MARK: - Gzip

/// Standard gzip (RFC 1952) built from the Compression framework's raw deflate
/// stream plus our own header and CRC32 trailer; `gunzip` reads it.
public enum Gzip {
    public static func compress(_ input: Data) -> Data {
        var out = Data([0x1f, 0x8b, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xff])
        out.append(deflate(input))
        var crc = crc32(input).littleEndian
        var size = UInt32(truncatingIfNeeded: input.count).littleEndian
        withUnsafeBytes(of: &crc) { out.append(contentsOf: $0) }
        withUnsafeBytes(of: &size) { out.append(contentsOf: $0) }
        return out
    }

    private static func deflate(_ input: Data) -> Data {
        let placeholder = UnsafeMutablePointer<UInt8>.allocate(capacity: 1)
        defer { placeholder.deallocate() }
        var stream = compression_stream(
            dst_ptr: placeholder, dst_size: 0, src_ptr: UnsafePointer(placeholder), src_size: 0, state: nil)
        guard compression_stream_init(&stream, COMPRESSION_STREAM_ENCODE, COMPRESSION_ZLIB) == COMPRESSION_STATUS_OK
        else { preconditionFailure("compression_stream_init failed") }
        defer { compression_stream_destroy(&stream) }

        let chunk = 1 << 16
        let buffer = UnsafeMutablePointer<UInt8>.allocate(capacity: chunk)
        defer { buffer.deallocate() }
        var out = Data()
        input.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let base = raw.bindMemory(to: UInt8.self).baseAddress ?? UnsafePointer(placeholder)
            stream.src_ptr = base
            stream.src_size = input.count
            while true {
                stream.dst_ptr = buffer
                stream.dst_size = chunk
                let status = compression_stream_process(&stream, Int32(COMPRESSION_STREAM_FINALIZE.rawValue))
                out.append(buffer, count: chunk - stream.dst_size)
                if status == COMPRESSION_STATUS_END { break }
                precondition(status == COMPRESSION_STATUS_OK, "deflate failed")
            }
        }
        return out
    }

    private static let table: [UInt32] = (0..<256).map { n -> UInt32 in
        var c = UInt32(n)
        for _ in 0..<8 { c = (c & 1) != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
        return c
    }

    static func crc32(_ data: Data) -> UInt32 {
        var c: UInt32 = 0xFFFF_FFFF
        for b in data { c = table[Int((c ^ UInt32(b)) & 0xFF)] ^ (c >> 8) }
        return c ^ 0xFFFF_FFFF
    }
}

/// Candidate minus baseline for each request index present in both, in index order.
/// Paired arms replay the same arrival schedule and prompts, so the difference for one
/// index is the wait the candidate arm added to that request.
public func pairedDifferences(baseline: [Int: Double], candidate: [Int: Double]) -> [Double] {
    candidate.keys.sorted().compactMap { i in baseline[i].map { candidate[i]! - $0 } }
}
