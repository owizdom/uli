// Track C2 stubs. Design 0004 section 5; implementers replace bodies, never signatures.

import Foundation

public struct BaseIdentity: Sendable, Equatable, Codable {
    public var artifact: String, revision: String, weightHash: String

    public init(artifact: String, revision: String, weightHash: String) {
        self.artifact = artifact
        self.revision = revision
        self.weightHash = weightHash
    }
}

public enum AdapterOrigin: String, Sendable, Codable { case local, hub }

public final class AdapterStore: @unchecked Sendable {
    public init(
        directory: URL, bank: AdapterBank, base: BaseIdentity,
        maxResident: Int = 4, maxDiskBytes: Int = 4 << 30
    ) throws {
        throw ULIError.unimplemented("AdapterStore.init")
    }

    public static func validate(_ id: String) throws -> AdapterID {
        throw ULIError.unimplemented("AdapterStore.validate")
    }

    public func importFile(
        _ file: URL, id: AdapterID, config: AdapterConfig, origin: AdapterOrigin = .local
    ) throws {
        throw ULIError.unimplemented("AdapterStore.importFile")
    }

    /// From the bank.
    public func save(_ id: AdapterID, config: AdapterConfig) throws {
        throw ULIError.unimplemented("AdapterStore.save")
    }

    /// Loads the adapter if needed and pins it.
    public func acquire(_ id: AdapterID) throws {
        throw ULIError.unimplemented("AdapterStore.acquire")
    }

    public func release(_ id: AdapterID) {
        fatalError("unimplemented: AdapterStore.release")
    }

    public func exportLoRAContainer(_ id: AdapterID, to directory: URL) throws {
        throw ULIError.unimplemented("AdapterStore.exportLoRAContainer")
    }

    public var storedIDs: [AdapterID] { fatalError("unimplemented: AdapterStore.storedIDs") }
    public var residentIDs: [AdapterID] { fatalError("unimplemented: AdapterStore.residentIDs") }
}
