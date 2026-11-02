// Support for the hub and job lifecycle tests (design 0005 section 10.6).

import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@testable import ULINode

/// Root suite. Every suite nests under it so the tests run one at a time: they share MLX's
/// global random state and one GPU.
@Suite("ULINodeHub", .serialized)
struct HubSuite {}

/// Bytes are tokens, which fits the 256-entry vocabulary of the tiny model. The chat template
/// concatenates message contents.
struct HubByteTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map { Int($0) } }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.map { UInt8(truncatingIfNeeded: $0) }, as: UTF8.self)
    }
    func convertTokenToId(_ token: String) -> Int? { token.utf8.first.map { Int($0) } }
    func convertIdToToken(_ id: Int) -> String? {
        String(decoding: [UInt8(truncatingIfNeeded: id)], as: UTF8.self)
    }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        messages.flatMap { ($0["content"] as? String).map { encode(text: $0, addSpecialTokens: false) } ?? [] }
    }
}

final class HubBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: T
    init(_ value: T) { stored = value }
    var value: T {
        get { lock.withLock { stored } }
        set { lock.withLock { stored = newValue } }
    }
    func update(_ body: (inout T) -> Void) { lock.withLock { body(&stored) } }
}

enum HubTiny {
    static let configJSON = """
        {
          "model_type": "qwen3_5_text",
          "hidden_size": 128,
          "num_hidden_layers": 4,
          "intermediate_size": 256,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 32,
          "linear_num_value_heads": 4,
          "linear_num_key_heads": 2,
          "linear_key_head_dim": 32,
          "linear_value_head_dim": 32,
          "linear_conv_kernel_dim": 4,
          "rms_norm_eps": 1e-6,
          "vocab_size": 256,
          "full_attention_interval": 4,
          "tie_word_embeddings": false
        }
        """

    static let identity = BaseIdentity(artifact: "tiny", revision: "0", weightHash: "h")
    static let adapterConfig = AdapterConfig(rank: 4, scale: 10)

    static func makeBase(seed: UInt64 = 7) throws -> BaseModel {
        MLXRandom.seed(seed)
        let config = try JSONDecoder().decode(
            Qwen35TextConfiguration.self, from: Data(configJSON.utf8))
        let model = Qwen35TextModel(config)
        quantize(model: model, groupSize: 64, bits: 4)
        try model.prepare()
        model.train(false)
        eval(model)
        return BaseModel(model: model, tokenizer: HubByteTokenizer())
    }

    static func waitUntil(timeout: Double = 120, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        return condition()
    }

    static func same(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && a.dtype == b.dtype && (a .== b).all().item(Bool.self)
    }

    static func openGate() -> TrainingGate {
        TrainingGate(
            now: { ProcessInfo.processInfo.systemUptime },
            read: { .init(mlxActive: 0, mlxLimit: 1 << 40, pressure: 1, freeBytes: 16 << 30, swapouts: 0) })
    }

    static func schedulerConfig() -> EngineSchedulerConfig {
        EngineSchedulerConfig(
            kvBytes: 64 << 20, maxConcurrentRequests: 4, prefillChunkSize: 16, mlxCacheLimitBytes: nil)
    }
}

enum HubData {
    static let jobID = "j-00000001"
    static let jobName = "tiny-job"
    static let system = "Classify."

    static func newMarker() -> String {
        "ULI-MARKER-" + UUID().uuidString.lowercased().prefix(8)
    }

    static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func sha256(of url: URL) throws -> String { sha256(try Data(contentsOf: url)) }

    /// Eight chat rows in file order. Row `badRow` (0-based) gets two user messages.
    static func rows(marker: String, badRow: Int? = nil) -> Data {
        var lines: [String] = []
        for i in 0 ..< 8 {
            var messages: [[String: String]] = [
                ["role": "system", "content": system],
                ["role": "user", "content": "q\(i) \(marker)"],
                ["role": "assistant", "content": "label\(i)"],
            ]
            if i == badRow {
                messages.insert(["role": "user", "content": "extra \(marker)"], at: 2)
            }
            let data = try! JSONSerialization.data(
                withJSONObject: ["messages": messages], options: [.sortedKeys])
            lines.append(String(decoding: data, as: UTF8.self))
        }
        return Data((lines.joined(separator: "\n") + "\n").utf8)
    }

    /// The training examples design 0005 section 4.3 prescribes, built without ChatTraining.
    static func examples(marker: String, tokenizer: any MLXLMCommon.Tokenizer) throws
        -> [TrainingExample]
    {
        try (0 ..< 8).map { i in
            let ids = try tokenizer.applyChatTemplate(
                messages: [
                    ["role": "system", "content": system],
                    ["role": "user", "content": "q\(i) \(marker)"],
                ], tools: nil, additionalContext: ["enable_thinking": false])
            return TrainingExample(
                prompt: tokenizer.decode(tokenIds: ids, skipSpecialTokens: false),
                completion: "label\(i)<|im_end|>")
        }
    }

    static let config = HubJobConfig(
        epochs: 1, decayEpochs: 0, learningRate: 1e-3, seed: 0, rank: 4, scale: 10,
        accumulation: 2, maxTokens: 64, checkpointEvery: 2)

    static func assignment(
        dataset: Data, checkpoint: (bytes: Data, updates: Int, microSteps: Int)? = nil
    ) -> HubAssignment {
        HubAssignment(
            id: jobID, name: jobName, base: "tiny", config: config,
            dataset: HubDatasetRef(sha256: sha256(dataset), bytes: Int64(dataset.count), rows: 8),
            checkpoint: checkpoint.map {
                HubCheckpointRef(
                    sha256: sha256($0.bytes), bytes: Int64($0.bytes.count), updates: $0.updates,
                    microSteps: $0.microSteps)
            })
    }

    /// Every regular file under `root` whose bytes contain `marker`.
    static func filesContaining(_ marker: String, under root: URL) -> [URL] {
        let needle = Data(marker.utf8)
        guard
            let walker = FileManager.default.enumerator(
                at: root, includingPropertiesForKeys: [.isRegularFileKey], options: [])
        else { return [] }
        var found: [URL] = []
        for case let url as URL in walker {
            guard (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
                let data = try? Data(contentsOf: url)
            else { continue }
            if data.range(of: needle) != nil { found.append(url) }
        }
        return found
    }

    static func mode(of url: URL) -> Int? {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
            let permissions = attributes[.posixPermissions] as? NSNumber
        else { return nil }
        return permissions.intValue & 0o777
    }

    static func exists(_ url: URL) -> Bool { FileManager.default.fileExists(atPath: url.path) }
}

struct FakeHubError: Error, CustomStringConvertible {
    var description: String
}

/// An in-memory hub: records every call and plays the assignment, cancel and acknowledgement
/// rules of design 0005 section 3.4.
final class FakeHub: HubTransport, @unchecked Sendable {
    struct CheckpointUpload {
        var job: String
        var updates: Int, microSteps: Int
        var sha256: String
        var writeSeconds: Double
        var bytes: Data
    }

    struct AdapterUpload {
        var job: String
        var sha256: String
        var bytes: Data
        var tokens = 0
    }

    private let lock = NSLock()
    private var _assignment: HubAssignment?
    private var _datasetBytes = Data()
    private var _checkpointBytes: Data?
    private var _cancelAtMicroSteps: Int?
    private var _cancelling = false
    private var _onHeartbeat: (@Sendable (HubHeartbeat, Int) throws -> Void)?
    private var _attempts: [HubHeartbeat] = []
    private var _delivered: [HubHeartbeat] = []
    private var _acked = false
    private var _checkpointUploads: [CheckpointUpload] = []
    private var _adapterUploads: [AdapterUpload] = []
    private var _downloads: [(job: String, file: HubJobFile)] = []
    private var _adapterFiles: [String: (bytes: Data, info: HubAdapterInfo)] = [:]
    private var _adapterFetches: [String] = []

    /// The job to hand out while the node reports no job and no outcome was acknowledged.
    var assignment: HubAssignment? {
        get { lock.withLock { _assignment } }
        set { lock.withLock { _assignment = newValue } }
    }
    var datasetBytes: Data {
        get { lock.withLock { _datasetBytes } }
        set { lock.withLock { _datasetBytes = newValue } }
    }
    var checkpointBytes: Data? {
        get { lock.withLock { _checkpointBytes } }
        set { lock.withLock { _checkpointBytes = newValue } }
    }
    /// Reply with a cancel for the assigned job once a heartbeat reports this many micro-steps.
    var cancelAtMicroSteps: Int? {
        get { lock.withLock { _cancelAtMicroSteps } }
        set { lock.withLock { _cancelAtMicroSteps = newValue } }
    }
    /// Called with each heartbeat and its 0-based attempt number before it is answered. A throw
    /// fails that heartbeat.
    var onHeartbeat: (@Sendable (HubHeartbeat, Int) throws -> Void)? {
        get { lock.withLock { _onHeartbeat } }
        set { lock.withLock { _onHeartbeat = newValue } }
    }

    /// Every heartbeat the node sent, answered or not.
    var attempts: [HubHeartbeat] { lock.withLock { _attempts } }
    /// The heartbeats that were answered 200.
    var delivered: [HubHeartbeat] { lock.withLock { _delivered } }
    /// True once a heartbeat carrying an ended job was answered.
    var acked: Bool { lock.withLock { _acked } }
    var checkpointUploads: [CheckpointUpload] { lock.withLock { _checkpointUploads } }
    var adapterUploads: [AdapterUpload] { lock.withLock { _adapterUploads } }
    var downloads: [(job: String, file: HubJobFile)] { lock.withLock { _downloads } }
    var adapterFetches: [String] { lock.withLock { _adapterFetches } }

    func setAdapterFile(_ id: String, bytes: Data, info: HubAdapterInfo) {
        lock.withLock { _adapterFiles[id] = (bytes, info) }
    }

    func heartbeat(_ beat: HubHeartbeat) async throws -> HubHeartbeatReply {
        let (hook, attempt) = lock.withLock { () -> ((@Sendable (HubHeartbeat, Int) throws -> Void)?, Int) in
            _attempts.append(beat)
            return (_onHeartbeat, _attempts.count - 1)
        }
        if let hook { try hook(beat, attempt) }
        return lock.withLock {
            _delivered.append(beat)
            if beat.job?.phase == "ended" { _acked = true }
            var reply = HubHeartbeatReply(assign: nil, cancel: [])
            if beat.job == nil, !_acked, let assignment = _assignment { reply.assign = assignment }
            if let assignment = _assignment, let job = beat.job, job.id == assignment.id,
                job.phase != "ended"
            {
                if let at = _cancelAtMicroSteps, job.microSteps >= at { _cancelling = true }
                if _cancelling { reply.cancel = [assignment.id] }
            }
            return reply
        }
    }

    func download(job: String, file: HubJobFile, to url: URL) async throws {
        let data: Data? = lock.withLock {
            _downloads.append((job, file))
            switch file {
            case .dataset: return _datasetBytes
            case .checkpoint: return _checkpointBytes
            }
        }
        guard let data else { throw FakeHubError(description: "no \(file.rawValue) for \(job)") }
        try data.write(to: url)
    }

    func uploadCheckpoint(
        job: String, from url: URL, updates: Int, microSteps: Int, sha256: String,
        writeSeconds: Double
    ) async throws {
        let bytes = try Data(contentsOf: url)
        lock.withLock {
            _checkpointUploads.append(
                CheckpointUpload(
                    job: job, updates: updates, microSteps: microSteps, sha256: sha256,
                    writeSeconds: writeSeconds, bytes: bytes))
        }
    }

    func uploadAdapter(job: String, from url: URL, sha256: String, tokens: Int) async throws {
        let bytes = try Data(contentsOf: url)
        lock.withLock { _adapterUploads.append(AdapterUpload(job: job, sha256: sha256, bytes: bytes, tokens: tokens)) }
    }

    func fetchAdapter(_ id: String, to url: URL) async throws -> HubAdapterInfo? {
        let entry: (bytes: Data, info: HubAdapterInfo)? = lock.withLock {
            _adapterFetches.append(id)
            return _adapterFiles[id]
        }
        guard let entry else { return nil }
        try entry.bytes.write(to: url)
        return entry.info
    }
}

/// A tiny base, bank, store, scheduler and job runner over a temporary node root.
final class HubRig: @unchecked Sendable {
    let root: URL
    let jobs: URL
    let adapters: URL
    let base: BaseModel
    let bank: AdapterBank
    let store: AdapterStore
    let scheduler: EngineScheduler
    let meter = RequestMeter()
    let hub = FakeHub()
    let identity: NodeIdentity
    let runner: JobRunner

    init() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("uli-hub-tests-\(UUID().uuidString)", isDirectory: true)
        jobs = root.appendingPathComponent("jobs", isDirectory: true)
        adapters = root.appendingPathComponent("adapters", isDirectory: true)
        try FileManager.default.createDirectory(at: jobs, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: adapters, withIntermediateDirectories: true)
        base = try HubTiny.makeBase()
        bank = try AdapterBank(base: base)
        store = try AdapterStore(directory: adapters, bank: bank, base: HubTiny.identity)
        scheduler = try EngineScheduler(
            base: base, bank: bank, store: store, config: HubTiny.schedulerConfig(),
            gate: HubTiny.openGate())
        identity = NodeIdentity(
            node: "tiny-node", instance: UUID().uuidString.lowercased(),
            url: "http://127.0.0.1:8081", base: "tiny", baseIdentity: HubTiny.identity)
        runner = JobRunner(
            hub: hub, identity: identity, scheduler: scheduler, base: base, bank: bank,
            store: store, jobsDirectory: jobs, meter: meter)
        scheduler.start()
    }

    var jobDirectory: URL { jobs.appendingPathComponent(HubData.jobID, isDirectory: true) }
    var storedAdapterFile: URL {
        adapters.appendingPathComponent(HubData.jobName, isDirectory: true)
            .appendingPathComponent("adapter.safetensors")
    }

    func close() async {
        await scheduler.stop()
        try? FileManager.default.removeItem(at: root)
    }

    /// The trainer the scheduler currently has attached, found without a public accessor.
    func attachedTrainer() -> Trainer? {
        for child in Mirror(reflecting: scheduler).children where child.label == "trainer" {
            if let trainer = child.value as? Trainer { return trainer }
        }
        return nil
    }

    /// Ticks until `until` holds or `ticks` rounds pass. The first `fastTicks` rounds wait 1 ms,
    /// the rest `pauseMillis`. Returns the number of ticks run.
    @discardableResult
    func drive(
        ticks: Int = 200, fastTicks: Int = 0, pauseMillis: UInt64 = 50,
        onTick: () -> Void = {}, until: () -> Bool
    ) async -> Int {
        for i in 0 ..< ticks {
            await runner.tick()
            onTick()
            if until() { return i + 1 }
            try? await Task.sleep(nanoseconds: (i < fastTicks ? 1 : pauseMillis) * 1_000_000)
        }
        return ticks
    }

    static func with<T>(_ body: (HubRig) async throws -> T) async throws -> T {
        let rig = try HubRig()
        do {
            let result = try await body(rig)
            await rig.close()
            return result
        } catch {
            await rig.close()
            throw error
        }
    }
}

/// Where `HubWireTests` and `HubClientTests` find the Go wire fixtures.
enum WireFixture {
    static func data(_ name: String) throws -> Data {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        return try Data(contentsOf: root.appendingPathComponent("hub/testdata/wire/\(name).json"))
    }

    static func object(_ name: String) throws -> NSDictionary {
        try #require(try JSONSerialization.jsonObject(with: data(name)) as? NSDictionary)
    }
}

/// A URLProtocol that answers from a queue and records each request.
final class StubState: @unchecked Sendable {
    struct Seen {
        var method: String
        var path: String
        var headers: [String: String]
        var body: Data
    }
    struct Reply {
        var status: Int
        var headers: [String: String] = [:]
        var body: Data = Data()
    }

    private let lock = NSLock()
    private var replies: [Reply] = []
    private var _seen: [Seen] = []

    func reset(_ replies: [Reply]) {
        lock.withLock {
            self.replies = replies
            _seen = []
        }
    }
    var seen: [Seen] { lock.withLock { _seen } }

    func next(_ request: Seen) -> Reply {
        lock.withLock {
            _seen.append(request)
            return replies.isEmpty ? Reply(status: 500) : replies.removeFirst()
        }
    }
}

final class StubURLProtocol: URLProtocol, @unchecked Sendable {
    static let state = StubState()

    static func session() -> URLSession {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubURLProtocol.self]
        return URLSession(configuration: configuration)
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        var body = request.httpBody ?? Data()
        if body.isEmpty, let stream = request.httpBodyStream {
            stream.open()
            var buffer = [UInt8](repeating: 0, count: 65536)
            while stream.hasBytesAvailable {
                let n = stream.read(&buffer, maxLength: buffer.count)
                if n <= 0 { break }
                body.append(buffer, count: n)
            }
            stream.close()
        }
        var headers: [String: String] = [:]
        for (key, value) in request.allHTTPHeaderFields ?? [:] { headers[key.lowercased()] = value }
        let url = request.url!
        let reply = Self.state.next(
            StubState.Seen(
                method: request.httpMethod ?? "GET", path: url.path, headers: headers, body: body))
        let response = HTTPURLResponse(
            url: url, statusCode: reply.status, httpVersion: "HTTP/1.1", headerFields: reply.headers)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: reply.body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
