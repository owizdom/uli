// Design 0004 section 5. The file format is docs/reference/adapter-format.md.

import CryptoKit
import Foundation
import MLX

public struct BaseIdentity: Sendable, Equatable, Codable {
    public var artifact: String, revision: String, weightHash: String

    public init(artifact: String, revision: String, weightHash: String) {
        self.artifact = artifact
        self.revision = revision
        self.weightHash = weightHash
    }
}

public enum AdapterOrigin: String, Sendable, Codable { case local, hub }

/// Adapters on disk under one directory, each in a directory named by its id, with an LRU of
/// adapters resident in the bank. Callers that use an adapter `acquire` it first, which
/// pins it, and `release` it afterwards.
public final class AdapterStore: @unchecked Sendable {
    static let weightsName = "adapter.safetensors"
    static let sidecarName = "adapter.json"
    static let format = "uli-adapter"
    static let version = 1

    private struct Sidecar {
        var config: AdapterConfig
        var origin: AdapterOrigin
        var sha256: String
    }

    private let directory: URL
    private let bank: AdapterBank
    private let base: BaseIdentity
    private let maxResident: Int
    private let maxDiskBytes: Int
    private let lock = NSLock()
    /// Resident adapters, least recently released first.
    private var resident: [AdapterID] = []
    private var pins: [AdapterID: Int] = [:]
    /// Last-use counter per stored adapter, for disk eviction.
    private var lastUse: [AdapterID: Int] = [:]
    private var clock = 0

    public init(
        directory: URL, bank: AdapterBank, base: BaseIdentity,
        maxResident: Int = 5, maxDiskBytes: Int = 4 << 30
    ) throws {
        self.directory = directory
        self.bank = bank
        self.base = base
        self.maxResident = maxResident
        self.maxDiskBytes = maxDiskBytes
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        // Seed the disk LRU from modification times, oldest first.
        let dated = Self.storedNames(directory).map { name -> (String, Date) in
            let url = directory.appendingPathComponent(name).appendingPathComponent(Self.weightsName)
            let date =
                (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate]
                    as? Date) ?? .distantPast
            return (name, date ?? .distantPast)
        }
        for (name, _) in dated.sorted(by: { $0.1 < $1.1 }) {
            clock += 1
            lastUse[AdapterID(name)] = clock
        }
    }

    /// `^[a-z0-9][a-z0-9._-]{0,63}$`, so an id can never name a path outside the store.
    public static func validate(_ id: String) throws -> AdapterID {
        let bytes = Array(id.utf8)
        func lowerOrDigit(_ b: UInt8) -> Bool { (b >= 97 && b <= 122) || (b >= 48 && b <= 57) }
        let ok =
            (1 ... 64).contains(bytes.count) && lowerOrDigit(bytes[0])
            && bytes.dropFirst().allSatisfy {
                lowerOrDigit($0) || $0 == 46 || $0 == 95 || $0 == 45
            }
        guard ok else { throw ULIError.invalidAdapterID(id) }
        return AdapterID(id)
    }

    /// Validates `file` against this model, copies it into the store and writes the sidecar.
    /// Fails with `adapterStoreFull` when the disk cap cannot be met by evicting hub adapters.
    public func importFile(
        _ file: URL, id: AdapterID, config: AdapterConfig, origin: AdapterOrigin = .local
    ) throws {
        _ = try Self.validate(id.raw)
        let arrays = try loadArrays(url: file)
        try bank.validate(arrays, config: config)
        let data = try Data(contentsOf: file)
        let sha = Self.hex(SHA256.hash(data: data))
        try lock.withLock {
            let replaced = Self.fileBytes(weights(id)) ?? 0
            try makeRoom(for: data.count - replaced, keeping: id)
            let dir = self.directory.appendingPathComponent(id.raw)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try data.write(to: weights(id), options: .atomic)
            let json: [String: Any] = [
                "format": Self.format, "version": Self.version, "id": id.raw,
                "rank": config.rank, "scale": Double(config.scale), "targets": config.targets,
                "dtype": "float32",
                "base": [
                    "artifact": base.artifact, "revision": base.revision,
                    "weightHash": base.weightHash,
                ],
                "sha256": sha, "bytes": data.count, "origin": origin.rawValue,
                "createdAt": ISO8601DateFormatter().string(from: Date()),
            ]
            try JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys])
                .write(to: sidecarURL(id), options: .atomic)
            // A resident copy of the old file is stale now.
            if (pins[id] ?? 0) == 0, let at = resident.firstIndex(of: id) {
                resident.remove(at: at)
                try? bank.remove(id)
            }
            touch(id)
        }
    }

    /// From the bank: writes the adapter's current arrays as a local adapter.
    public func save(_ id: AdapterID, config: AdapterConfig) throws {
        _ = try Self.validate(id.raw)
        let temporary = directory.appendingPathComponent(".save-\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: temporary) }
        try bank.save(id, to: temporary)
        try importFile(temporary, id: id, config: config)
    }

    /// Loads the adapter if needed and pins it.
    public func acquire(_ id: AdapterID) throws {
        _ = try Self.validate(id.raw)
        try lock.withLock {
            if resident.contains(id) {
                pins[id, default: 0] += 1
                touch(id)
                return
            }
            guard FileManager.default.fileExists(atPath: sidecarURL(id).path) else {
                throw ULIError.unknownAdapter(id)
            }
            if resident.count >= maxResident {
                guard let victim = resident.first(where: { (pins[$0] ?? 0) == 0 }) else {
                    throw ULIError.adapterCacheFull
                }
                resident.removeAll { $0 == victim }
                try? bank.remove(victim)
            }
            let sidecar = try readSidecar(id)
            try verify(id, sidecar)
            try bank.load(id, from: weights(id), config: sidecar.config)
            resident.append(id)
            pins[id] = 1
            touch(id)
        }
    }

    /// Unpins one `acquire`. The adapter stays resident until it is the least recently
    /// released and a load needs the slot.
    public func release(_ id: AdapterID) {
        lock.withLock {
            guard let count = pins[id], count > 0 else { return }
            pins[id] = count - 1
            if count == 1, let at = resident.firstIndex(of: id) {
                resident.remove(at: at)
                resident.append(id)
            }
        }
    }

    /// Writes the layout `LoRAContainer.from(directory:)` reads (design 0004 section 5.3).
    public func exportLoRAContainer(_ id: AdapterID, to directory: URL) throws {
        _ = try Self.validate(id.raw)
        try acquire(id)
        defer { release(id) }
        let sidecar = try lock.withLock { try readSidecar(id) }
        let arrays = try bank.parameters(of: id)
        let layout = bank.exportLayout()
        var exported: [String: MLXArray] = [:]
        for (key, array) in arrays {
            guard let dot = key.lastIndex(of: "."),
                let full = layout.modulePaths[String(key[..<dot])]
            else { throw ULIError.adapterFile("no wrapped layer for \(key)") }
            exported[full + String(key[dot...])] = array
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try MLX.save(
            arrays: exported, url: directory.appendingPathComponent("adapters.safetensors"))
        let config: [String: Any] = [
            "num_layers": layout.layerCount, "fine_tune_type": "lora",
            "lora_parameters": [
                "rank": sidecar.config.rank, "scale": Double(sidecar.config.scale),
                "dropout": 0.0, "keys": sidecar.config.targets,
            ],
        ]
        try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appendingPathComponent("adapter_config.json"), options: .atomic)
    }

    /// The directory that holds one subdirectory per stored adapter.
    public var storeDirectory: URL { directory }

    /// Adapters on disk, in id order.
    public var storedIDs: [AdapterID] {
        Self.storedNames(directory).sorted().map { AdapterID($0) }
    }

    /// Adapters in memory, least recently released first.
    public var residentIDs: [AdapterID] { lock.withLock { resident } }

    // MARK: Internal seams for EngineScheduler

    /// The in-memory adapter cap this store was built with.
    var residentLimit: Int { maxResident }

    /// Pins `id` only if it is already resident, so no array is loaded. True when pinned.
    func pinIfResident(_ id: AdapterID) -> Bool {
        lock.withLock {
            guard resident.contains(id) else { return false }
            pins[id, default: 0] += 1
            touch(id)
            return true
        }
    }

    /// Adapters with at least one outstanding pin.
    var pinnedIDs: [AdapterID] { lock.withLock { pins.filter { $0.value > 0 }.keys.sorted { $0.raw < $1.raw } } }

    // MARK: Private

    private func weights(_ id: AdapterID) -> URL {
        directory.appendingPathComponent(id.raw).appendingPathComponent(Self.weightsName)
    }

    private func sidecarURL(_ id: AdapterID) -> URL {
        directory.appendingPathComponent(id.raw).appendingPathComponent(Self.sidecarName)
    }

    private func touch(_ id: AdapterID) {
        clock += 1
        lastUse[id] = clock
    }

    private static func storedNames(_ directory: URL) -> [String] {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        return names.filter {
            FileManager.default.fileExists(
                atPath: directory.appendingPathComponent($0).appendingPathComponent(sidecarName).path)
        }
    }

    private static func fileBytes(_ url: URL) -> Int? {
        try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int
    }

    private static func hex(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Frees `extra` bytes under `maxDiskBytes` by removing least recently used hub adapters
    /// that are not pinned. Local adapters are never removed. Call under the lock.
    private func makeRoom(for extra: Int, keeping keep: AdapterID) throws {
        func used() -> Int {
            storedIDs.reduce(0) { $0 + (Self.fileBytes(weights($1)) ?? 0) }
        }
        while used() + extra > maxDiskBytes {
            let hubs = storedIDs.filter {
                $0 != keep && (pins[$0] ?? 0) == 0 && ((try? readSidecar($0))?.origin == .hub)
            }
            guard let victim = hubs.min(by: { (lastUse[$0] ?? 0) < (lastUse[$1] ?? 0) }) else {
                throw ULIError.adapterStoreFull
            }
            if let at = resident.firstIndex(of: victim) {
                resident.remove(at: at)
                try? bank.remove(victim)
            }
            lastUse[victim] = nil
            try FileManager.default.removeItem(at: directory.appendingPathComponent(victim.raw))
        }
    }

    private func readSidecar(_ id: AdapterID) throws -> Sidecar {
        let data: Data
        do { data = try Data(contentsOf: sidecarURL(id)) } catch {
            throw ULIError.adapterFile("sidecar \(Self.sidecarName) unreadable: \(error)")
        }
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ULIError.adapterFile("sidecar \(Self.sidecarName) is not a JSON object")
        }
        func field<T>(_ name: String, _ type: T.Type) throws -> T {
            guard let value = json[name] as? T else {
                throw ULIError.adapterFile("sidecar field \(name) missing or of the wrong type")
            }
            return value
        }
        guard try field("format", String.self) == Self.format else {
            throw ULIError.adapterFile("format is not \(Self.format)")
        }
        guard try field("version", Int.self) == Self.version else {
            throw ULIError.adapterFile("version is not \(Self.version)")
        }
        guard try field("id", String.self) == id.raw else {
            throw ULIError.adapterFile("sidecar id does not match the directory \(id.raw)")
        }
        guard try field("dtype", String.self) == "float32" else {
            throw ULIError.adapterFile("dtype is not float32")
        }
        let rank = try field("rank", Int.self)
        let scale = try field("scale", NSNumber.self).floatValue
        let targets = try field("targets", [String].self)
        let origin = AdapterOrigin(rawValue: try field("origin", String.self))
        guard let origin else { throw ULIError.adapterFile("origin is neither local nor hub") }
        return Sidecar(
            config: AdapterConfig(rank: rank, scale: scale, targets: targets),
            origin: origin, sha256: try field("sha256", String.self))
    }

    /// Format and version were checked by `readSidecar`. Next: sha256 and byte count, base
    /// identity. Key set, shapes, dtype and finiteness are checked by `AdapterBank.validate`.
    private func verify(_ id: AdapterID, _ sidecar: Sidecar) throws {
        let data: Data
        do { data = try Data(contentsOf: weights(id)) } catch {
            throw ULIError.adapterFile("sha256 not checked, \(Self.weightsName) unreadable: \(error)")
        }
        let json: [String: Any]?
        do {
            json = try JSONSerialization.jsonObject(
                with: Data(contentsOf: sidecarURL(id))) as? [String: Any]
        } catch {
            throw ULIError.adapterFile("sidecar \(Self.sidecarName) unreadable: \(error)")
        }
        guard Self.hex(SHA256.hash(data: data)) == sidecar.sha256,
            json?["bytes"] as? Int == data.count
        else { throw ULIError.adapterFile("sha256 or byte count differs from the sidecar") }
        let recorded = json?["base"] as? [String: Any]
        guard recorded?["artifact"] as? String == base.artifact,
            recorded?["revision"] as? String == base.revision,
            recorded?["weightHash"] as? String == base.weightHash
        else { throw ULIError.adapterFile("base identity differs from the resident base") }
        try bank.validate(try loadArrays(url: weights(id)), config: sidecar.config)
    }
}
