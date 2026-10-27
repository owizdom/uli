// Machine, source and model probes. A run that cannot record all three refuses to start
// (design 0002, rule 2).

import CryptoKit
import Foundation

// MARK: - Records

public struct MachineInfo: Codable, Equatable, Sendable {
    public var chip: String
    public var gpuCores: Int
    public var ramBytes: Int
    public var macOSVersion: String
    /// `AC Power` or `Battery Power`, as `pmset -g batt` reports it.
    public var powerSource: String
    public var lowPowerMode: Bool
    public var thermalState: String

    public init(
        chip: String, gpuCores: Int, ramBytes: Int, macOSVersion: String, powerSource: String,
        lowPowerMode: Bool, thermalState: String
    ) {
        self.chip = chip
        self.gpuCores = gpuCores
        self.ramBytes = ramBytes
        self.macOSVersion = macOSVersion
        self.powerSource = powerSource
        self.lowPowerMode = lowPowerMode
        self.thermalState = thermalState
    }
}

public struct SourceInfo: Codable, Equatable, Sendable {
    public var gitCommit: String
    public var gitDirty: Bool
    /// File name to sha256 for each `patches/mlx-swift-lm/*.patch`.
    public var patchHashes: [String: String]
    /// `MLX_SWIFT_LM_PIN` and `MLX_SWIFT_PIN` from `scripts/bootstrap.sh`.
    public var vendorPins: [String: String]

    public init(gitCommit: String, gitDirty: Bool, patchHashes: [String: String], vendorPins: [String: String]) {
        self.gitCommit = gitCommit
        self.gitDirty = gitDirty
        self.patchHashes = patchHashes
        self.vendorPins = vendorPins
    }
}

public struct ModelInfo: Codable, Equatable, Sendable {
    public var directory: String
    /// Hugging Face commit the artifact was downloaded at, when the directory records it.
    public var revision: String?
    /// sha256 over the sorted `name:sha256` lines of the index and every shard it names.
    public var weightHash: String
    public var weightFiles: [String: String]

    public init(directory: String, revision: String?, weightHash: String, weightFiles: [String: String]) {
        self.directory = directory
        self.revision = revision
        self.weightHash = weightHash
        self.weightFiles = weightFiles
    }
}

// MARK: - Helpers

public enum Shell {
    /// Runs a tool and returns its stdout; throws on a non-zero exit or a missing tool.
    public static func run(_ path: String, _ args: [String], cwd: URL? = nil) throws -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: path)
        p.arguments = args
        p.currentDirectoryURL = cwd
        let out = Pipe()
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { throw MeasureError.cannotRecord("\(path): \(error)") }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard p.terminationStatus == 0 else {
            throw MeasureError.cannotRecord("\(path) \(args.joined(separator: " ")) exited \(p.terminationStatus)")
        }
        return String(decoding: data, as: UTF8.self)
    }
}

public func sha256Hex(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

/// Streams the file in 8 MB chunks so a multi-GB shard never sits in memory.
public func sha256Hex(fileAt url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    while let chunk = try handle.read(upToCount: 8 << 20), !chunk.isEmpty {
        hasher.update(data: chunk)
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

// MARK: - Machine

public enum MachineProbe {
    public static func thermalString(_ s: ProcessInfo.ThermalState) -> String {
        switch s {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    /// `AC Power` or `Battery Power` from the first line of `pmset -g batt`.
    public static func powerSource() throws -> String {
        let text = try Shell.run("/usr/bin/pmset", ["-g", "batt"])
        guard let line = text.split(separator: "\n").first,
            let open = line.firstIndex(of: "'"),
            let close = line[line.index(after: open)...].firstIndex(of: "'")
        else { throw MeasureError.cannotRecord("pmset -g batt: no power source line") }
        return String(line[line.index(after: open)..<close])
    }

    static func gpuCores() throws -> Int {
        let ioreg = try Shell.run("/usr/sbin/ioreg", ["-r", "-c", "AGXAccelerator", "-d", "1"])
        for line in ioreg.split(separator: "\n") where line.contains("\"gpu-core-count\"") {
            if let n = Int(line.split(separator: "=").last?.trimmingCharacters(in: .whitespaces) ?? "") { return n }
        }
        let sp = try Shell.run("/usr/sbin/system_profiler", ["SPDisplaysDataType"])
        for line in sp.split(separator: "\n") where line.contains("Total Number of Cores") {
            if let n = Int(line.split(separator: ":").last?.trimmingCharacters(in: .whitespaces) ?? "") { return n }
        }
        throw MeasureError.cannotRecord("GPU core count not found in ioreg or system_profiler")
    }

    /// The fields that change during a run: power source, low-power mode, thermal state.
    public static func probe() throws -> MachineInfo {
        let chip = try Shell.run("/usr/sbin/sysctl", ["-n", "machdep.cpu.brand_string"])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !chip.isEmpty else { throw MeasureError.cannotRecord("empty chip name") }
        guard let ram = Int(
            try Shell.run("/usr/sbin/sysctl", ["-n", "hw.memsize"]).trimmingCharacters(in: .whitespacesAndNewlines)),
            ram > 0
        else { throw MeasureError.cannotRecord("hw.memsize unreadable") }
        let os = try Shell.run("/usr/bin/sw_vers", ["-productVersion"]).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !os.isEmpty else { throw MeasureError.cannotRecord("empty macOS version") }
        let info = ProcessInfo.processInfo
        return MachineInfo(
            chip: chip, gpuCores: try gpuCores(), ramBytes: ram, macOSVersion: os,
            powerSource: try powerSource(), lowPowerMode: info.isLowPowerModeEnabled,
            thermalState: thermalString(info.thermalState))
    }
}

// MARK: - Source

public enum SourceProbe {
    /// Lines of the form `NAME_PIN=value` in `scripts/bootstrap.sh`.
    public static func parsePins(_ text: String) -> [String: String] {
        var pins: [String: String] = [:]
        for line in text.split(separator: "\n") {
            let parts = line.split(separator: "=", maxSplits: 1)
            guard parts.count == 2, parts[0].hasSuffix("_PIN"),
                parts[0].allSatisfy({ $0.isUppercase || $0 == "_" || $0.isNumber })
            else { continue }
            pins[String(parts[0])] = String(parts[1]).trimmingCharacters(in: .whitespaces)
        }
        return pins
    }

    /// Records the commit, dirty flag, patch hashes and vendor pins of the repo at `root`.
    public static func probe(repoRoot root: URL) throws -> SourceInfo {
        let commit = try Shell.run("/usr/bin/git", ["rev-parse", "HEAD"], cwd: root)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard commit.count == 40 else { throw MeasureError.cannotRecord("git rev-parse HEAD gave '\(commit)'") }
        let dirty = !(try Shell.run("/usr/bin/git", ["status", "--porcelain"], cwd: root))
            .trimmingCharacters(in: .whitespacesAndNewlines).isEmpty

        let patchDir = root.appendingPathComponent("patches/mlx-swift-lm")
        let names: [String]
        do { names = try FileManager.default.contentsOfDirectory(atPath: patchDir.path).filter { $0.hasSuffix(".patch") } }
        catch { throw MeasureError.cannotRecord("patches/mlx-swift-lm unreadable: \(error)") }
        guard !names.isEmpty else { throw MeasureError.cannotRecord("no patches in \(patchDir.path)") }
        var patches: [String: String] = [:]
        for n in names { patches[n] = try sha256Hex(fileAt: patchDir.appendingPathComponent(n)) }

        let bootstrap = root.appendingPathComponent("scripts/bootstrap.sh")
        guard let text = try? String(contentsOf: bootstrap, encoding: .utf8) else {
            throw MeasureError.cannotRecord("scripts/bootstrap.sh unreadable")
        }
        let pins = parsePins(text)
        guard !pins.isEmpty else { throw MeasureError.cannotRecord("no vendor pins in bootstrap.sh") }
        return SourceInfo(gitCommit: commit, gitDirty: dirty, patchHashes: patches, vendorPins: pins)
    }

    /// Walks up from `start` to the directory that holds `scripts/bootstrap.sh`.
    public static func findRepoRoot(from start: URL) throws -> URL {
        var dir = start.standardizedFileURL
        for _ in 0..<12 {
            if FileManager.default.fileExists(atPath: dir.appendingPathComponent("scripts/bootstrap.sh").path) {
                return dir
            }
            dir = dir.deletingLastPathComponent()
        }
        throw MeasureError.cannotRecord("repository root not found above \(start.path)")
    }
}

// MARK: - Model

public enum ModelProbe {
    /// Hashes `model.safetensors.index.json` and every shard it names.
    public static func probe(directory: URL) throws -> ModelInfo {
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        guard let data = try? Data(contentsOf: indexURL),
            let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let map = obj["weight_map"] as? [String: String], !map.isEmpty
        else { throw MeasureError.cannotRecord("no readable model.safetensors.index.json in \(directory.path)") }

        var files: [String: String] = ["model.safetensors.index.json": sha256Hex(data)]
        for shard in Set(map.values) {
            let url = directory.appendingPathComponent(shard)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw MeasureError.cannotRecord("shard \(shard) named by the index is missing")
            }
            files[shard] = try sha256Hex(fileAt: url)
        }
        let joined = files.keys.sorted().map { "\($0):\(files[$0]!)\n" }.joined()
        return ModelInfo(
            directory: directory.path, revision: revision(directory), weightHash: sha256Hex(Data(joined.utf8)),
            weightFiles: files)
    }

    /// The Hugging Face downloader names `.cache/huggingface/trees/<commit>.json`.
    static func revision(_ directory: URL) -> String? {
        let trees = directory.appendingPathComponent(".cache/huggingface/trees")
        let names = (try? FileManager.default.contentsOfDirectory(atPath: trees.path)) ?? []
        let hex = names.compactMap { n -> String? in
            let stem = n.replacingOccurrences(of: ".json", with: "")
            return stem.count == 40 && stem.allSatisfy(\.isHexDigit) ? stem : nil
        }
        return hex.sorted().first
    }
}

// MARK: - Preflight

public struct Probes: Sendable {
    public var machine: @Sendable () throws -> MachineInfo
    public var source: @Sendable () throws -> SourceInfo
    public var model: @Sendable (URL) throws -> ModelInfo

    public init(
        machine: @escaping @Sendable () throws -> MachineInfo, source: @escaping @Sendable () throws -> SourceInfo,
        model: @escaping @Sendable (URL) throws -> ModelInfo
    ) {
        self.machine = machine
        self.source = source
        self.model = model
    }

    /// The real probes; the repository root is found by walking up from `start`.
    public static func live(from start: URL) -> Probes {
        Probes(
            machine: { try MachineProbe.probe() },
            source: { try SourceProbe.probe(repoRoot: SourceProbe.findRepoRoot(from: start)) },
            model: { try ModelProbe.probe(directory: $0) })
    }
}

public struct Preflight: Sendable {
    public var machine: MachineInfo
    public var source: SourceInfo
    public var model: ModelInfo
    public var startedAt: Date

    /// Records source, model and machine state, or throws `MeasureError.cannotRecord`.
    public static func begin(modelDirectory: URL, probes: Probes) throws -> Preflight {
        func wrap<T>(_ what: String, _ body: () throws -> T) throws -> T {
            do { return try body() }
            catch let e as MeasureError { throw MeasureError.cannotRecord("\(what): \(e)") }
            catch { throw MeasureError.cannotRecord("\(what): \(error)") }
        }
        let source = try wrap("source") { try probes.source() }
        let model = try wrap("model") { try probes.model(modelDirectory) }
        let machine = try wrap("machine") { try probes.machine() }
        return Preflight(machine: machine, source: source, model: model, startedAt: Date())
    }
}
