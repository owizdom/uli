// Track I2. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Installs uli's adapter layer into the base model once and holds any number
/// of adapters. Exactly one adapter, or none, is active per forward pass.
public final class AdapterBank: @unchecked Sendable {
    public init(base: BaseModel, targets: [String] = AdapterConfig.v1Targets) throws {
        throw ULIError.unimplemented("AdapterBank.init")
    }

    public var adapterIDs: [AdapterID] { [] }
    public var active: AdapterID? { nil }

    public func create(_ id: AdapterID, config: AdapterConfig, seed: UInt64) throws {
        throw ULIError.unimplemented("AdapterBank.create")
    }

    public func remove(_ id: AdapterID) throws {
        throw ULIError.unimplemented("AdapterBank.remove")
    }

    /// Takes effect on the next forward pass. `nil` selects the base model alone.
    public func setActive(_ id: AdapterID?) throws {
        throw ULIError.unimplemented("AdapterBank.setActive")
    }

    /// The adapter's low-rank arrays, flattened by module path.
    public func parameters(of id: AdapterID) throws -> [String: MLXArray] {
        throw ULIError.unimplemented("AdapterBank.parameters")
    }

    public func save(_ id: AdapterID, to url: URL) throws {
        throw ULIError.unimplemented("AdapterBank.save")
    }

    public func load(_ id: AdapterID, from url: URL, config: AdapterConfig) throws {
        throw ULIError.unimplemented("AdapterBank.load")
    }
}
