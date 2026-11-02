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
    func uploadAdapter(job: String, from url: URL, sha256: String, tokens: Int) async throws
    /// Nil on 404.
    func fetchAdapter(_ id: String, to url: URL) async throws -> HubAdapterInfo?
}

public final class HubClient: HubTransport {
    private let baseURL: URL
    private let apiKey: String
    private let session: URLSession

    /// A session that keeps no response cache, so downloaded training data exists only where the
    /// job runner writes it.
    public static func uncachedSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.urlCache = nil
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        return URLSession(configuration: config)
    }

    public init(baseURL: URL, apiKey: String, session: URLSession = HubClient.uncachedSession()) {
        self.baseURL = baseURL
        self.apiKey = apiKey
        self.session = session
    }

    /// The status of a `ULIError.hub` raised for a refused request, or nil for other errors.
    static func status(of error: Error) -> Int? {
        guard case ULIError.hub(let message) = error,
            let range = message.range(of: #": \d{3}\b"#, options: .regularExpression)
        else { return nil }
        return Int(message[range].dropFirst(2))
    }

    private func makeRequest(_ method: String, _ path: String, timeout: TimeInterval) -> URLRequest {
        var root = baseURL.absoluteString
        while root.hasSuffix("/") { root.removeLast() }
        var request = URLRequest(url: URL(string: root + path) ?? baseURL)
        request.httpMethod = method
        request.timeoutInterval = timeout
        request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        return request
    }

    private func refusal(_ request: URLRequest, _ response: HTTPURLResponse, _ body: Data) -> ULIError {
        let text = String(decoding: body.prefix(200), as: UTF8.self)
        return .hub("\(request.httpMethod ?? "GET") \(request.url?.path ?? ""): \(response.statusCode) \(text)")
    }

    private func transport(_ request: URLRequest, _ error: Error) -> ULIError {
        .hub("\(request.httpMethod ?? "GET") \(request.url?.path ?? ""): \(error)")
    }

    private func send(_ request: URLRequest, body: Data? = nil, file: URL? = nil) async throws
        -> (Data, HTTPURLResponse)
    {
        do {
            let (data, response): (Data, URLResponse)
            if let file {
                (data, response) = try await session.upload(for: request, fromFile: file)
            } else if let body {
                (data, response) = try await session.upload(for: request, from: body)
            } else {
                (data, response) = try await session.data(for: request)
            }
            guard let http = response as? HTTPURLResponse else {
                throw ULIError.hub("\(request.httpMethod ?? "GET") \(request.url?.path ?? ""): not an HTTP response")
            }
            return (data, http)
        } catch let error as ULIError {
            throw error
        } catch {
            throw transport(request, error)
        }
    }

    public func heartbeat(_ beat: HubHeartbeat) async throws -> HubHeartbeatReply {
        var request = makeRequest("POST", "/v1/nodes/\(beat.node)/heartbeat", timeout: 10)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let (data, response) = try await send(request, body: try JSONEncoder().encode(beat))
        guard response.statusCode == 200 else { throw refusal(request, response, data) }
        do {
            return try JSONDecoder().decode(HubHeartbeatReply.self, from: data)
        } catch {
            throw transport(request, error)
        }
    }

    public func download(job: String, file: HubJobFile, to url: URL) async throws {
        let request = makeRequest("GET", "/v1/jobs/\(job)/\(file.rawValue)", timeout: 300)
        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw ULIError.hub("GET \(request.url?.path ?? ""): not an HTTP response")
            }
            guard http.statusCode == 200 else { throw refusal(request, http, data) }
            try? FileManager.default.removeItem(at: url)
            guard
                FileManager.default.createFile(
                    atPath: url.path, contents: data, attributes: [.posixPermissions: 0o600])
            else {
                throw ULIError.hub("GET \(request.url?.path ?? ""): cannot write \(url.path)")
            }
        } catch let error as ULIError {
            throw error
        } catch {
            throw transport(request, error)
        }
    }

    public func uploadCheckpoint(
        job: String, from url: URL, updates: Int, microSteps: Int,
        sha256: String, writeSeconds: Double
    ) async throws {
        var request = makeRequest("PUT", "/v1/jobs/\(job)/checkpoint", timeout: 600)
        request.setValue(String(updates), forHTTPHeaderField: "Uli-Updates")
        request.setValue(String(microSteps), forHTTPHeaderField: "Uli-Micro-Steps")
        request.setValue(sha256, forHTTPHeaderField: "Uli-Sha256")
        request.setValue(String(writeSeconds), forHTTPHeaderField: "Uli-Write-Seconds")
        let (data, response) = try await send(request, file: url)
        guard response.statusCode == 200 else { throw refusal(request, response, data) }
    }

    public func uploadAdapter(job: String, from url: URL, sha256: String, tokens: Int) async throws {
        var request = makeRequest("PUT", "/v1/jobs/\(job)/adapter", timeout: 600)
        request.setValue(String(tokens), forHTTPHeaderField: "Uli-Tokens")
        request.setValue(sha256, forHTTPHeaderField: "Uli-Sha256")
        let (data, response) = try await send(request, file: url)
        guard response.statusCode == 200 else { throw refusal(request, response, data) }
    }

    public func fetchAdapter(_ id: String, to url: URL) async throws -> HubAdapterInfo? {
        let request = makeRequest("GET", "/v1/adapters/\(id)", timeout: 300)
        let (data, response) = try await send(request)
        if response.statusCode == 404 { return nil }
        guard response.statusCode == 200 else { throw refusal(request, response, data) }
        guard let sha = response.value(forHTTPHeaderField: "Uli-Sha256"),
            let rank = response.value(forHTTPHeaderField: "Uli-Rank").flatMap({ Int($0) }),
            let scale = response.value(forHTTPHeaderField: "Uli-Scale").flatMap({ Float($0) })
        else {
            throw ULIError.hub("GET \(request.url?.path ?? ""): the answer lacks Uli-Sha256, Uli-Rank or Uli-Scale")
        }
        try data.write(to: url, options: .atomic)
        return HubAdapterInfo(sha256: sha, rank: rank, scale: scale)
    }
}
