// Evidence bundle writer: the layout in design 0002.

import Foundation

public struct RunMetadata: Codable, Equatable, Sendable {
    public var run: String
    public var arguments: [String]
    public var startedAt: Date
    public var endedAt: Date
    public var exitCode: Int
    public var source: SourceInfo
    public var model: ModelInfo
    /// Machine state (power source, low-power mode, thermal state) at start and end.
    public var machineStart: MachineInfo
    public var machineEnd: MachineInfo
    /// `"m0"` or `"enginev2"` (design 0004 section 8.2); nil in bundles written before M1.
    public var engine: String?
    /// The EngineV2 driver's settings for the run; nil for `m0`.
    public var engineConfig: [String: JSONNode]?

    public init(
        run: String, arguments: [String], startedAt: Date, endedAt: Date, exitCode: Int, source: SourceInfo,
        model: ModelInfo, machineStart: MachineInfo, machineEnd: MachineInfo,
        engine: String? = nil, engineConfig: [String: JSONNode]? = nil
    ) {
        self.engine = engine
        self.engineConfig = engineConfig
        self.run = run
        self.arguments = arguments
        self.startedAt = startedAt
        self.endedAt = endedAt
        self.exitCode = exitCode
        self.source = source
        self.model = model
        self.machineStart = machineStart
        self.machineEnd = machineEnd
    }
}

public struct Summary: Codable, Equatable, Sendable {
    public var run: String
    /// False when the sampler had a gap above 1 s or an event is missing: the run cannot back a claim.
    public var valid: Bool
    public var invalidReasons: [String]
    public var validity: ValidityReport
    public var verdicts: [Verdict]
    public var results: [String: JSONNode]

    public init(
        run: String, valid: Bool, invalidReasons: [String], validity: ValidityReport, verdicts: [Verdict],
        results: [String: JSONNode]
    ) {
        self.run = run
        self.valid = valid
        self.invalidReasons = invalidReasons
        self.validity = validity
        self.verdicts = verdicts
        self.results = results
    }
}

public struct Manifest: Codable, Equatable, Sendable {
    public struct Entry: Codable, Equatable, Sendable {
        public var file: String
        public var sha256: String
        public var size: Int
    }
    public var files: [Entry]
}

public enum EvidenceBundle {
    static func encoder(pretty: Bool) -> JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = pretty ? [.sortedKeys, .prettyPrinted] : [.sortedKeys]
        e.dateEncodingStrategy = .iso8601
        return e
    }

    /// One compact JSON object per line.
    public static func jsonLines<T: Encodable>(_ items: [T]) -> Data {
        let enc = encoder(pretty: false)
        var out = Data()
        for item in items {
            if let line = try? enc.encode(item) {
                out.append(line)
                out.append(0x0A)
            }
        }
        return out
    }

    /// Writes the five files; `manifest.json` goes last and lists the other four.
    public static func write(
        to dir: URL, metadata: RunMetadata, events: [Event], samples: [Sample], summary: Summary
    ) throws {
        do { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
        catch { throw MeasureError.io("\(dir.path): \(error)") }
        let pretty = encoder(pretty: true)
        let files: [(String, Data)] = [
            ("metadata.json", try pretty.encode(metadata)),
            ("events.jsonl.gz", Gzip.compress(jsonLines(events))),
            ("samples.jsonl.gz", Gzip.compress(jsonLines(samples))),
            ("summary.json", try pretty.encode(summary)),
        ]
        var entries: [Manifest.Entry] = []
        for (name, data) in files {
            try data.write(to: dir.appendingPathComponent(name))
            entries.append(.init(file: name, sha256: sha256Hex(data), size: data.count))
        }
        let manifest = try pretty.encode(Manifest(files: entries.sorted { $0.file < $1.file }))
        try manifest.write(to: dir.appendingPathComponent("manifest.json"))
    }
}
