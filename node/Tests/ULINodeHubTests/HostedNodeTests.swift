// Design 0006 section 10.9.2, HN1 to HN6: HostedNode, the node bundle a program that builds its
// own engine hosts. HN5 and HN6 reach the fake hub of HubTestSupport.swift through a loopback
// HTTP bridge, because HostedNode builds its own HubClient from `options.hubURL`.

import Foundation
import HTTPTypes
import Hummingbird
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import NIOCore
import Testing

@testable import ULINode

/// A loopback HTTP server that forwards the routes of design 0005 section 3.2 to a `FakeHub`.
final class HubBridge: @unchecked Sendable {
    let hub: FakeHub
    private let port = HubBox<Int?>(nil)
    private var task: Task<Void, Never>?
    private let scratch: URL

    init(hub: FakeHub) {
        self.hub = hub
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("uli-bridge-\(UUID().uuidString)", isDirectory: true)
        try? FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    private func ok(_ data: Data = Data(), type: String = "application/json") -> Response {
        var headers = HTTPFields()
        headers[.contentType] = type
        return Response(status: .ok, headers: headers, body: .init(byteBuffer: ByteBuffer(data: data)))
    }

    private func header(_ request: Request, _ name: String) -> String {
        HTTPField.Name(name).flatMap { request.headers[$0] } ?? ""
    }

    func start() async throws -> URL {
        let hub = self.hub
        let scratch = self.scratch
        let router = Router()
        router.post("/v1/nodes/:node/heartbeat") { [self] request, _ -> Response in
            let body = try await request.body.collect(upTo: 1 << 24)
            let beat = try JSONDecoder().decode(HubHeartbeat.self, from: Data(buffer: body))
            let reply = try await hub.heartbeat(beat)
            return ok(try JSONEncoder().encode(reply))
        }
        router.get("/v1/jobs/:job/:file") { [self] _, context -> Response in
            let job = try context.parameters.require("job")
            guard let file = HubJobFile(rawValue: try context.parameters.require("file")) else {
                return Response(status: .notFound)
            }
            let url = scratch.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: url) }
            try await hub.download(job: job, file: file, to: url)
            return ok(try Data(contentsOf: url), type: "application/octet-stream")
        }
        router.put("/v1/jobs/:job/checkpoint") { [self] request, context -> Response in
            let job = try context.parameters.require("job")
            let body = try await request.body.collect(upTo: 1 << 30)
            let url = scratch.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: url) }
            try Data(buffer: body).write(to: url)
            try await hub.uploadCheckpoint(
                job: job, from: url, updates: Int(header(request, "Uli-Updates")) ?? -1,
                microSteps: Int(header(request, "Uli-Micro-Steps")) ?? -1,
                sha256: header(request, "Uli-Sha256"),
                writeSeconds: Double(header(request, "Uli-Write-Seconds")) ?? 0)
            return ok()
        }
        router.put("/v1/jobs/:job/adapter") { [self] request, context -> Response in
            let job = try context.parameters.require("job")
            let body = try await request.body.collect(upTo: 1 << 30)
            let url = scratch.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: url) }
            try Data(buffer: body).write(to: url)
            try await hub.uploadAdapter(job: job, from: url, sha256: header(request, "Uli-Sha256"), tokens: Int(header(request, "Uli-Tokens")) ?? 0)
            return ok()
        }
        router.get("/v1/adapters/:id") { _, _ -> Response in Response(status: .notFound) }

        let port = self.port
        let application = Application(
            router: router,
            configuration: .init(address: .hostname("127.0.0.1", port: 0)),
            onServerRunning: { channel in port.value = channel.localAddress?.port })
        task = Task { try? await application.runService(gracefulShutdownSignals: []) }
        guard await HubTiny.waitUntil(timeout: 30, { port.value != nil }), let bound = port.value else {
            throw FakeHubError(description: "the loopback hub did not start")
        }
        return URL(string: "http://127.0.0.1:\(bound)")!
    }

    func stop() {
        task?.cancel()
        try? FileManager.default.removeItem(at: scratch)
    }
}

extension HubSuite {
    @Suite("HostedNode", .serialized)
    struct HostedNodeTests {
        private static func temporaryDirectory() throws -> URL {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("uli-hosted-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            return url
        }

        /// A fresh tiny `Qwen35TextModel`, as `HubTiny.makeBase` builds it.
        private static func makeModel() throws -> (Qwen35TextModel, HubByteTokenizer) {
            let base = try HubTiny.makeBase()
            let model = try #require(base.model as? Qwen35TextModel)
            return (model, HubByteTokenizer())
        }

        /// The engine of design 0004 section 1.1 at tiny scale, built the way the provider builds
        /// its own, with the node's observer.
        private static func makeEngine(
            _ model: Qwen35TextModel, tokenizer: HubByteTokenizer, observer: any CBv2LoopObserver
        ) -> EngineV2 {
            let caches = model.newCacheV2 { CBv2LayerCache(layerIndex: $0, kind: $1) }
            return EngineV2(
                model: CBv2SteppableLanguageModelAdapter(model),
                layerKinds: model.cbv2LayerKinds,
                backend: CBv2ContiguousKVBackend(
                    config: .init(bytesCapacity: 64 << 20, kvDType: .bfloat16)),
                cacheProvider: CBv2LayerCacheBank(caches: caches),
                sampler: CBv2GreedySampler(),
                detokenizerFactory: CBv2TextDetokenizerFactory(tokenizer: tokenizer),
                schedulerConfig: .init(
                    maxConcurrentRequests: 4, maxBatchedTokensPerStep: 2048,
                    prefillChunkSize: 16, maxWaiting: 64, enablePrefixCache: false),
                loopObserver: observer)
        }

        private static func rows(_ count: Int, marker: String) -> Data {
            var lines: [String] = []
            for i in 0 ..< count {
                let messages: [[String: String]] = [
                    ["role": "system", "content": HubData.system],
                    ["role": "user", "content": "q\(i) \(marker)"],
                    ["role": "assistant", "content": "label\(i)"],
                ]
                let data = try! JSONSerialization.data(
                    withJSONObject: ["messages": messages], options: [.sortedKeys])
                lines.append(String(decoding: data, as: UTF8.self))
            }
            return Data((lines.joined(separator: "\n") + "\n").utf8)
        }

        @Test("HN1_routeSplitsBaseAdapterAndForeignModels")
        func hn1() throws {
            #expect(try HostedNode.route(model: "qwen", baseID: "qwen") == .base)
            #expect(try HostedNode.route(model: "qwen:x", baseID: "qwen") == .adapter(AdapterID("x")))
            #expect(try HostedNode.route(model: "other", baseID: "qwen") == .notHosted)
            #expect(try HostedNode.route(model: "other:x", baseID: "qwen") == .notHosted)
            #expect(throws: ULIError.invalidAdapterID("A/../b")) {
                try HostedNode.route(model: "qwen:A/../b", baseID: "qwen")
            }
            #expect(throws: ULIError.invalidAdapterID("")) {
                try HostedNode.route(model: "qwen:", baseID: "qwen")
            }
        }

        @Test("HN2_refusalFollowsTheSection106Table")
        func hn2() {
            let id = AdapterID("x")
            let table: [(Error, Int, String)] = [
                (ULIError.invalidAdapterID("A/b"), 400, "invalid_adapter_id"),
                (ULIError.unknownAdapter(id), 404, "adapter_not_found"),
                (ULIError.adapterNotServable(id), 409, "adapter_training"),
                (ULIError.adapterRowMismatch, 409, "adapters_disabled"),
                (ULIError.adapterCacheFull, 429, "engine_capacity"),
                (ULIError.engineRefused("full"), 429, "engine_capacity"),
                (ULIError.stopped, 503, "stopped"),
                (FakeHubError(description: "unrelated"), 500, "internal_error"),
            ]
            for (error, status, code) in table {
                let refusal = HostedNode.refusal(for: error)
                #expect(refusal.status == status, "\(error): status \(refusal.status)")
                #expect(refusal.code == code, "\(error): code \(refusal.code)")
            }
        }

        @Test("HN3_installsOnceAndCountsTheWrappedProjections")
        func hn3() throws {
            let root = try Self.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            let (model, tokenizer) = try Self.makeModel()
            let options = HostedNode.Options(
                baseID: "tiny", advertisedURL: "http://127.0.0.1:8000",
                adaptersDirectory: root.appendingPathComponent("adapters"),
                jobsDirectory: root.appendingPathComponent("jobs"))

            let node = try HostedNode(
                model: model, tokenizer: tokenizer, identity: HubTiny.identity, options: options)

            let wrapped = model.namedModules().filter { $0.1 is AdapterLayerProtocol }.count
            #expect(node.siteCount > 0)
            #expect(node.siteCount == wrapped)
            #expect(throws: ULIError.alreadyInstalled) {
                _ = try HostedNode(
                    model: model, tokenizer: tokenizer, identity: HubTiny.identity, options: options)
            }
        }

        @Test("HN4_optionsFromEnvironmentFollowSection107")
        func hn4() throws {
            // Defaults.
            let defaults = try HostedNode.Options.fromEnvironment(
                [:], defaultBaseID: "slot-model", advertisedURL: "http://127.0.0.1:8000")
            #expect(defaults.baseID == "slot-model")
            #expect(defaults.advertisedURL == "http://127.0.0.1:8000")
            #expect(defaults.adaptersDirectory == HostedNode.defaultAdaptersDirectory)
            #expect(defaults.jobsDirectory == HostedNode.defaultJobsDirectory)
            #expect(defaults.hubURL == nil)
            #expect(defaults.apiKey == nil)
            #expect(defaults.nodeID == "darkbloom-local")
            #expect(defaults.maxAdaptersPerBatch == 4)

            // A hub URL with no key anywhere.
            let home = try Self.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: home) }
            var refused: Error?
            do {
                _ = try HostedNode.Options.fromEnvironment(
                    ["ULI_HUB_URL": "http://127.0.0.1:8080", "HOME": home.path],
                    defaultBaseID: "slot-model", advertisedURL: "http://127.0.0.1:8000")
            } catch {
                refused = error
            }
            guard case ULIError.invalidConfig? = refused else {
                Issue.record("expected invalidConfig, got \(String(describing: refused))")
                return
            }

            // Every variable.
            let adapters = home.appendingPathComponent("a")
            let jobs = home.appendingPathComponent("j")
            let all = try HostedNode.Options.fromEnvironment(
                [
                    "ULI_BASE_ID": "env-base",
                    "ULI_HUB_URL": "http://hub.test:8080",
                    "ULI_API_KEY": "secret",
                    "ULI_NODE_ID": "env-node",
                    "ULI_ADVERTISE_URL": "http://10.0.0.5:9000",
                    "ULI_ADAPTERS_DIR": adapters.path,
                    "ULI_JOBS_DIR": jobs.path,
                    "HOME": home.path,
                ],
                defaultBaseID: "slot-model", advertisedURL: "http://127.0.0.1:8000")
            #expect(all.baseID == "env-base")
            #expect(all.hubURL == URL(string: "http://hub.test:8080"))
            #expect(all.apiKey == "secret")
            #expect(all.nodeID == "env-node")
            #expect(all.advertisedURL == "http://10.0.0.5:9000")
            #expect(all.adaptersDirectory.path == adapters.path)
            #expect(all.jobsDirectory.path == jobs.path)
        }

        @Test("HN5_aHostedNodeTrainsAJobAndAdvertisesItsURL")
        func hn5() async throws {
            let root = try Self.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            let hub = FakeHub()
            let bridge = HubBridge(hub: hub)
            defer { bridge.stop() }
            let hubURL = try await bridge.start()

            let marker = HubData.newMarker()
            let dataset = Self.rows(16, marker: marker)
            hub.datasetBytes = dataset
            hub.assignment = HubAssignment(
                id: HubData.jobID, name: HubData.jobName, base: "tiny", config: HubData.config,
                dataset: HubDatasetRef(
                    sha256: HubData.sha256(dataset), bytes: Int64(dataset.count), rows: 16),
                checkpoint: nil)

            let (model, tokenizer) = try Self.makeModel()
            let options = HostedNode.Options(
                baseID: "tiny", advertisedURL: "http://127.0.0.1:8000",
                adaptersDirectory: root.appendingPathComponent("adapters"),
                jobsDirectory: root.appendingPathComponent("jobs"),
                hubURL: hubURL, apiKey: "secret")
            let node = try HostedNode(
                model: model, tokenizer: tokenizer, identity: HubTiny.identity, options: options)
            let engine = Self.makeEngine(model, tokenizer: tokenizer, observer: node.loopObserver)
            do {
                try node.engineStarted(engine)
                let finished = await HubTiny.waitUntil(timeout: 120) { hub.acked }
                await node.stop()
                await engine.shutdown()
                #expect(finished, "the job outcome was never acknowledged within 120 s")
            } catch {
                await node.stop()
                await engine.shutdown()
                throw error
            }

            #expect(hub.delivered.last?.job?.outcome == "succeeded")
            let upload = try #require(hub.adapterUploads.first)
            let stored = options.adaptersDirectory
                .appendingPathComponent(HubData.jobName, isDirectory: true)
                .appendingPathComponent("adapter.safetensors")
            #expect(upload.sha256 == (try HubData.sha256(of: stored)))
            let left = (try? FileManager.default.contentsOfDirectory(atPath: options.jobsDirectory.path)) ?? []
            #expect(left.isEmpty, "jobs directory holds \(left)")
            #expect(!hub.attempts.isEmpty)
            #expect(hub.attempts.allSatisfy { $0.url == options.advertisedURL })
        }

        @Test("HN6_unbindRecordsOneFinishedRequestEach")
        func hn6() async throws {
            let root = try Self.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            let hub = FakeHub()
            let bridge = HubBridge(hub: hub)
            defer { bridge.stop() }
            let hubURL = try await bridge.start()

            let (model, tokenizer) = try Self.makeModel()
            let options = HostedNode.Options(
                baseID: "tiny", advertisedURL: "http://127.0.0.1:8000",
                adaptersDirectory: root.appendingPathComponent("adapters"),
                jobsDirectory: root.appendingPathComponent("jobs"),
                hubURL: hubURL, apiKey: "secret")
            let node = try HostedNode(
                model: model, tokenizer: tokenizer, identity: HubTiny.identity, options: options)
            let engine = Self.makeEngine(model, tokenizer: tokenizer, observer: node.loopObserver)
            do {
                try node.engineStarted(engine)
                for i in 1 ... 3 {
                    let id = CBv2RequestID(UInt64(i))
                    node.bind(id, adapter: nil)
                    node.unbind(id)
                }
                let sentBefore = hub.attempts.count
                // Two further heartbeats, so the last was built after the three pairs.
                let seen = await HubTiny.waitUntil(timeout: 120) { hub.attempts.count >= sentBefore + 2 }
                await node.stop()
                await engine.shutdown()
                #expect(seen, "no heartbeat followed the three pairs")
                let beat = try #require(hub.attempts.last)
                #expect(beat.load.requestsPerMinute == 3.0)
            } catch {
                await node.stop()
                await engine.shutdown()
                throw error
            }
        }
    }
}
