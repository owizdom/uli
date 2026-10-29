// Track I2. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Installs uli's adapter layer into the base model once and holds any number
/// of adapters. Exactly one adapter, or none, is active per forward pass.
public final class AdapterBank: @unchecked Sendable {
    private struct Entry {
        var config: AdapterConfig
        var arrays: [String: MLXArray]
    }

    /// One wrapped projection: path key (`layers.N.<target>`), the target
    /// relative to its decoder layer, and the input and output widths.
    private struct Site {
        var path: String
        var target: String
        var inputDims: Int
        var outputDims: Int
    }

    private let lock = NSLock()
    private let binding = AdapterBinding()
    private let sites: [Site]
    private let root: Module
    private let layerCount: Int
    private var entries: [AdapterID: Entry] = [:]
    private var order: [AdapterID] = []
    private var activeID: AdapterID?

    public init(base: BaseModel, targets: [String] = AdapterConfig.v1Targets) throws {
        let root = base.model as Module
        if root.namedModules().contains(where: { $0.1 is AdapterLayerProtocol }) {
            throw ULIError.alreadyInstalled
        }
        let binding = self.binding
        var sites: [Site] = []
        for (index, layer) in base.model.loraLayers.enumerated() {
            let present = Dictionary(
                layer.namedModules().map { ($0.0, $0.1) }, uniquingKeysWith: { first, _ in first })
            var updates: [(String, Module)] = []
            for target in targets {
                guard let linear = present[target] as? Linear else { continue }
                let path = "layers.\(index).\(target)"
                let wrapped: Module
                if let quantized = linear as? QuantizedLinear {
                    wrapped = AdapterQuantizedLinear(
                        wrapping: quantized, path: path, binding: binding)
                } else {
                    wrapped = AdapterLinear(wrapping: linear, path: path, binding: binding)
                }
                let (outputDims, inputDims) = linear.shape
                updates.append((target, wrapped))
                sites.append(
                    Site(path: path, target: target, inputDims: inputDims, outputDims: outputDims))
            }
            if !updates.isEmpty { layer.update(modules: .unflattened(updates)) }
        }
        root.invalidateCompiledTraces()
        self.sites = sites
        self.root = root
        self.layerCount = base.model.loraLayers.count
    }

    public var adapterIDs: [AdapterID] { lock.withLock { order } }
    public var active: AdapterID? { lock.withLock { activeID } }

    /// Initialises `a` uniformly in +-1/sqrt(inputDims) from `seed`, and `b` at
    /// zero, so a fresh adapter equals the base. Leaves `active` unchanged.
    ///
    /// Evaluates MLX arrays on the calling thread. Call it only while no scheduler loop is
    /// running a unit for this model: one loop owns the GPU (spec 0001, section 4.2).
    public func create(_ id: AdapterID, config: AdapterConfig, seed: UInt64) throws {
        let chosen = sites.filter { config.targets.contains($0.target) }
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: max(chosen.count, 1))
        var arrays: [String: MLXArray] = [:]
        for (site, key) in zip(chosen, keys) {
            let bound = 1 / Float(site.inputDims).squareRoot()
            arrays[site.path + ".lora_a"] = MLXRandom.uniform(
                low: -bound, high: bound, [site.inputDims, config.rank], key: key)
            arrays[site.path + ".lora_b"] = MLXArray.zeros(
                [config.rank, site.outputDims], dtype: .float32)
        }
        eval(Array(arrays.values))
        store(id, Entry(config: config, arrays: arrays))
    }

    public func remove(_ id: AdapterID) throws {
        try lock.withLock {
            guard entries.removeValue(forKey: id) != nil else { throw ULIError.unknownAdapter(id) }
            order.removeAll { $0 == id }
            if activeID == id {
                activeID = nil
                binding.bound = nil
            }
        }
    }

    /// Takes effect on the next forward pass. `nil` selects the base model alone.
    public func setActive(_ id: AdapterID?) throws {
        try lock.withLock {
            guard let id else {
                activeID = nil
                binding.bound = nil
                return
            }
            guard let entry = entries[id] else { throw ULIError.unknownAdapter(id) }
            activeID = id
            binding.bound = .init(arrays: entry.arrays, scale: entry.config.scale)
        }
    }

    /// The adapter's low-rank arrays, flattened by module path.
    public func parameters(of id: AdapterID) throws -> [String: MLXArray] {
        try arrays(of: id)
    }

    /// Writes the adapter's arrays to `url`.
    ///
    /// Evaluates MLX arrays on the calling thread. Call it only while no scheduler loop is
    /// running a unit for this model: one loop owns the GPU (spec 0001, section 4.2).
    public func save(_ id: AdapterID, to url: URL) throws {
        try MLX.save(arrays: try arrays(of: id), url: url)
    }

    /// Reads and validates an adapter file, then stores it under `id`.
    ///
    /// Evaluates MLX arrays on the calling thread. Call it only while no scheduler loop is
    /// running a unit for this model: one loop owns the GPU (spec 0001, section 4.2).
    public func load(_ id: AdapterID, from url: URL, config: AdapterConfig) throws {
        let loaded = try loadArrays(url: url)
        let expected = sites.filter { config.targets.contains($0.target) }
        var wanted: [String: [Int]] = [:]
        for site in expected {
            wanted[site.path + ".lora_a"] = [site.inputDims, config.rank]
            wanted[site.path + ".lora_b"] = [config.rank, site.outputDims]
        }
        guard Set(loaded.keys) == Set(wanted.keys) else {
            throw ULIError.unimplemented("AdapterBank.load: keys in \(url.lastPathComponent) do not match this model")
        }
        for (key, shape) in wanted where loaded[key]!.shape != shape {
            throw ULIError.unimplemented("AdapterBank.load: \(key) has shape \(loaded[key]!.shape), expected \(shape)")
        }
        eval(Array(loaded.values))
        store(id, Entry(config: config, arrays: loaded))
    }

    // MARK: Internal seam for AdapterStore

    /// Checks a file's arrays against this model's sites and `config`. Throws
    /// `ULIError.adapterFile` with the failed check in its message: `key set`, `shape`,
    /// `dtype`, then `finite`.
    func validate(_ arrays: [String: MLXArray], config: AdapterConfig) throws {
        var wanted: [String: [Int]] = [:]
        for site in sites where config.targets.contains(site.target) {
            wanted[site.path + ".lora_a"] = [site.inputDims, config.rank]
            wanted[site.path + ".lora_b"] = [config.rank, site.outputDims]
        }
        guard Set(arrays.keys) == Set(wanted.keys) else {
            throw ULIError.adapterFile("key set does not match this model")
        }
        for (key, shape) in wanted.sorted(by: { $0.key < $1.key }) where arrays[key]!.shape != shape {
            throw ULIError.adapterFile(
                "\(key) has shape \(arrays[key]!.shape), expected shape \(shape)")
        }
        for (key, array) in arrays.sorted(by: { $0.key < $1.key }) where array.dtype != .float32 {
            throw ULIError.adapterFile("\(key) has dtype \(array.dtype), expected dtype float32")
        }
        for (key, array) in arrays.sorted(by: { $0.key < $1.key }) {
            let ok = (abs(array.asType(.float32)) .< Float.infinity).all().item(Bool.self)
            if !ok { throw ULIError.adapterFile("\(key) holds values that are not finite") }
        }
    }

    /// Each wrapped layer's key from the model root (`namedModules()` path), by site path,
    /// plus the decoder layer count, for the `LoRAContainer` export.
    func exportLayout() -> (modulePaths: [String: String], layerCount: Int) {
        var paths: [String: String] = [:]
        for (name, module) in root.namedModules() {
            if let layer = module as? AdapterLayerProtocol { paths[layer.adapterPath] = name }
        }
        return (paths, layerCount)
    }

    // MARK: Internal seam for Trainer and Scheduler

    func arrays(of id: AdapterID) throws -> [String: MLXArray] {
        try lock.withLock {
            guard let entry = entries[id] else { throw ULIError.unknownAdapter(id) }
            return entry.arrays
        }
    }

    /// Runs `body` with `arrays` bound as the adapter in every wrapped layer,
    /// then restores the previous binding.
    func withBound<T>(
        _ id: AdapterID, arrays: [String: MLXArray], _ body: () throws -> T
    ) rethrows -> T {
        let scale = lock.withLock { entries[id]?.config.scale ?? AdapterConfig().scale }
        let previous = binding.bound
        binding.bound = .init(arrays: arrays, scale: scale)
        defer { binding.bound = previous }
        return try body()
    }

    /// Stores updated arrays after an optimizer step; same keys and shapes only.
    func replace(_ id: AdapterID, arrays: [String: MLXArray]) throws {
        try lock.withLock {
            guard var entry = entries[id] else { throw ULIError.unknownAdapter(id) }
            guard Set(arrays.keys) == Set(entry.arrays.keys),
                arrays.allSatisfy({ entry.arrays[$0.key]!.shape == $0.value.shape })
            else {
                throw ULIError.unimplemented("AdapterBank.replace: keys or shapes differ")
            }
            entry.arrays = arrays
            entries[id] = entry
            if activeID == id {
                binding.bound = .init(arrays: arrays, scale: entry.config.scale)
            }
        }
    }

    private func store(_ id: AdapterID, _ entry: Entry) {
        lock.withLock {
            if entries.updateValue(entry, forKey: id) == nil { order.append(id) }
            if activeID == id {
                binding.bound = .init(arrays: entry.arrays, scale: entry.config.scale)
            }
        }
    }
}

// Per-row binding for EngineV2 forwards (design 0004 section 3.1).
extension AdapterBank {
    /// Binds `adapters[i]` to row i of the next forward's batch, `nil` meaning the base
    /// model. Resolves each distinct adapter once and builds its row-index array here, so
    /// the wrapped layers only read the binding. Throws `unknownAdapter` and leaves the
    /// previous row binding in place.
    func bindRows(_ adapters: [AdapterID?]) throws {
        let resolved: [(AdapterID, Entry)] = try lock.withLock {
            var seen: [AdapterID] = []
            for case let id? in adapters where !seen.contains(id) { seen.append(id) }
            return try seen.map { id in
                guard let entry = entries[id] else { throw ULIError.unknownAdapter(id) }
                return (id, entry)
            }
        }
        var groups: [AdapterBinding.RowGroup] = []
        var order: [Int32] = []
        for (id, entry) in resolved {
            let indices = adapters.indices.filter { adapters[$0] == id }.map { Int32($0) }
            order.append(contentsOf: indices)
            groups.append(
                .init(
                    arrays: entry.arrays, scale: entry.config.scale,
                    rows: MLXArray(indices)))
        }
        let baseIndices = adapters.indices.filter { adapters[$0] == nil }.map { Int32($0) }
        order.append(contentsOf: baseIndices)
        var restore = [Int32](repeating: 0, count: order.count)
        for (position, row) in order.enumerated() { restore[Int(row)] = Int32(position) }
        binding.rows = .init(
            count: adapters.count, groups: groups,
            baseRows: baseIndices.isEmpty ? nil : MLXArray(baseIndices),
            restore: MLXArray(restore))
    }

    /// Removes the row binding. The single binding, if any, applies again.
    func clearRows() { binding.rows = nil }

    /// True once after a wrapped layer saw a batch whose size differs from the bound rows.
    func takeRowFault() -> Bool { binding.takeFault() }

    var hasBinding: Bool { binding.rows != nil || binding.bound != nil }
}
