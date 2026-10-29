// Design 0005 section 3.2: the node's side of the hub routes.

import Foundation

public enum HubJobFile: String, Sendable { case dataset, checkpoint }

public struct HubAdapterInfo: Sendable, Equatable {
    public var sha256: String
    public var rank: Int
    public var scale: Float

    public init(sha256: String, rank: Int, scale: Float) {
        self.sha256 = sha256
        self.rank = rank
        self.scale = scale
    }
}

public protocol HubTransport: Sendable {
    func heartbeat(_ beat: HubHeartbeat) async throws -> HubHeartbeatReply
    func download(job: String, file: HubJobFile, to url: URL) async throws
    func uploadCheckpoint(
        job: String, from url: URL, updates: Int, microSteps: Int,
        sha256: String, writeSeconds: Double) async throws
    func uploadAdapter(job: String, from url: URL, sha256: String) async throws
    /// Nil on 404.
    func fetchAdapter(_ id: String, to url: URL) async throws -> HubAdapterInfo?
}

public final class HubClient: HubTransport {
    private let baseURL: URL
    private let apiKey: String
    private let session: URLSession

    public init(baseURL: URL, apiKey: String, session: URLSession = .shared) {
        self.baseURL = baseURL
        self.apiKey = apiKey
        self.session = session
    }

    public func heartbeat(_ beat: HubHeartbeat) async throws -> HubHeartbeatReply {
        throw ULIError.unimplemented
    }

    public func download(job: String, file: HubJobFile, to url: URL) async throws {
        throw ULIError.unimplemented
    }

    public func uploadCheckpoint(
        job: String, from url: URL, updates: Int, microSteps: Int,
        sha256: String, writeSeconds: Double
    ) async throws {
        throw ULIError.unimplemented
    }

    public func uploadAdapter(job: String, from url: URL, sha256: String) async throws {
        throw ULIError.unimplemented
    }

    public func fetchAdapter(_ id: String, to url: URL) async throws -> HubAdapterInfo? {
        throw ULIError.unimplemented
    }
}
