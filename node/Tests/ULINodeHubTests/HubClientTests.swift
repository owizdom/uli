// Design 0005 section 10.6, NH1 to NH4: the wire types and HubClient, over a stubbed URLProtocol
// and the Go fixtures in hub/testdata/wire.

import Foundation
import Testing

@testable import ULINode

extension HubSuite {
    @Suite("HubClient", .serialized)
    struct HubClientTests {
        private let baseURL = URL(string: "http://hub.test:8080")!

        private func client() -> HubClient {
            HubClient(baseURL: baseURL, apiKey: "secret-key", session: StubURLProtocol.session())
        }

        private func fixtureHeartbeat() -> HubHeartbeat {
            HubHeartbeat(
                node: "macbook-pro", instance: "6c1f3d0e-6a2b-4e8f-9a4d-2b7d1c0e9f31",
                url: "http://127.0.0.1:8081", base: "qwen3.5-9b",
                baseIdentity: BaseIdentity(
                    artifact: "Qwen3.5-9B-MLX-4bit-mtp", revision: "556dcba57d",
                    weightHash: "<sha256>"),
                adapters: HubAdapters(stored: ["banking77"], resident: [], maxResident: 5),
                queueDepth: 0,
                load: HubLoad(requestsPerMinute: 12.0, trainingShare: 0.42, longestPieceSeconds: 0.15),
                job: HubNodeJob(
                    id: "j-7f3a0c11", phase: "training", microSteps: 2460, updates: 615,
                    losses: HubLosses(from: 601, values: [0.43, 0.41]), outcome: "", error: "",
                    dataDeleted: false))
        }

        @Test("NH1_heartbeatRequestAndReplyMatchTheGoFixtures")
        func nh1() async throws {
            let reply = try WireFixture.data("heartbeat-reply")
            StubURLProtocol.state.reset([.init(status: 200, body: reply)])

            let decoded = try await client().heartbeat(fixtureHeartbeat())

            let seen = try #require(StubURLProtocol.state.seen.first)
            #expect(StubURLProtocol.state.seen.count == 1)
            #expect(seen.method == "POST")
            #expect(seen.path == "/v1/nodes/macbook-pro/heartbeat")
            #expect(seen.headers["authorization"] == "Bearer secret-key")
            let sent = try #require(try JSONSerialization.jsonObject(with: seen.body) as? NSDictionary)
            #expect(sent == (try WireFixture.object("heartbeat")))

            let assign = try #require(decoded.assign)
            #expect(decoded.cancel == [])
            #expect(assign.id == "j-7f3a0c11")
            #expect(assign.name == "banking77")
            #expect(assign.base == "qwen3.5-9b")
            #expect(assign.config.epochs == 3)
            #expect(assign.config.decayEpochs == 1)
            #expect(assign.config.learningRate == 0.0001)
            #expect(assign.config.seed == 0)
            #expect(assign.config.rank == 8)
            #expect(assign.config.scale == 10)
            #expect(assign.config.accumulation == 4)
            #expect(assign.config.maxTokens == 256)
            #expect(assign.config.checkpointEvery == 25)
            #expect(assign.dataset == HubDatasetRef(sha256: "<sha256>", bytes: 655360, rows: 2000))
            #expect(
                assign.checkpoint
                    == HubCheckpointRef(
                        sha256: "<sha256>", bytes: 196_608_000, updates: 600, microSteps: 2400))
        }

        @Test("NH2_jobConfigMapsToTrainingAndAdapterConfig")
        func nh2() async throws {
            StubURLProtocol.state.reset([.init(status: 200, body: try WireFixture.data("heartbeat-reply"))])
            let decoded = try await client().heartbeat(fixtureHeartbeat())
            let config = try #require(decoded.assign).config

            let training = config.trainingConfig
            #expect(training == TrainingConfig(seed: 0, epochs: 3, decayEpochs: 1))
            #expect(training.learningRate.bitPattern == Float(1e-4).bitPattern)
            #expect(config.adapterConfig == AdapterConfig())
        }

        @Test("NH3_uploadCheckpointSendsHeadersAndBytesThenNamesA409")
        func nh3() async throws {
            let file = FileManager.default.temporaryDirectory
                .appendingPathComponent("uli-nh3-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: file) }
            let bytes = Data((0 ..< 1000).map { UInt8(truncatingIfNeeded: $0 &* 31) })
            try bytes.write(to: file)
            let sha = HubData.sha256(bytes)
            StubURLProtocol.state.reset([.init(status: 200), .init(status: 409, body: Data("stale".utf8))])

            try await client().uploadCheckpoint(
                job: "j-1", from: file, updates: 2, microSteps: 4, sha256: sha, writeSeconds: 0.25)

            let seen = try #require(StubURLProtocol.state.seen.first)
            #expect(seen.method == "PUT")
            #expect(seen.path == "/v1/jobs/j-1/checkpoint")
            #expect(seen.headers["authorization"] == "Bearer secret-key")
            #expect(seen.headers["uli-updates"] == "2")
            #expect(seen.headers["uli-micro-steps"] == "4")
            #expect(seen.headers["uli-sha256"] == sha)
            #expect(Double(seen.headers["uli-write-seconds"] ?? "") == 0.25)
            #expect(seen.body == bytes)

            do {
                try await client().uploadCheckpoint(
                    job: "j-1", from: file, updates: 2, microSteps: 4, sha256: sha, writeSeconds: 0.25)
                Issue.record("a 409 did not throw")
            } catch ULIError.hub(let message) {
                #expect(message.contains("/v1/jobs/j-1/checkpoint"), "message was: \(message)")
                #expect(message.contains("409"), "message was: \(message)")
            }
        }

        @Test("C3_uploadAdapterSendsTheTokenTotalInUliTokens")
        func c3() async throws {
            let file = FileManager.default.temporaryDirectory
                .appendingPathComponent("uli-c3-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: file) }
            let bytes = Data((0 ..< 300).map { UInt8(truncatingIfNeeded: $0 &* 13) })
            try bytes.write(to: file)
            let sha = HubData.sha256(bytes)
            StubURLProtocol.state.reset([.init(status: 200)])

            try await client().uploadAdapter(job: "j-1", from: file, sha256: sha, tokens: 123_456)

            let seen = try #require(StubURLProtocol.state.seen.first)
            #expect(seen.method == "PUT")
            #expect(seen.path == "/v1/jobs/j-1/adapter")
            #expect(seen.headers["authorization"] == "Bearer secret-key")
            #expect(seen.headers["uli-tokens"] == "123456")
            #expect(seen.headers["uli-sha256"] == sha)
            #expect(seen.body == bytes)
        }

        @Test("NH4_fetchAdapterWritesFileAndReturnsInfoThenNilOn404")
        func nh4() async throws {
            let file = FileManager.default.temporaryDirectory
                .appendingPathComponent("uli-nh4-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: file) }
            let bytes = Data((0 ..< 500).map { UInt8(truncatingIfNeeded: $0 &* 7) })
            let sha = HubData.sha256(bytes)
            StubURLProtocol.state.reset([
                .init(
                    status: 200,
                    headers: [
                        "Uli-Sha256": sha, "Uli-Rank": "8", "Uli-Scale": "10",
                        "Uli-Base": "qwen3.5-9b",
                    ], body: bytes),
                .init(status: 404),
            ])

            let info = try await client().fetchAdapter("banking77", to: file)

            #expect(info == HubAdapterInfo(sha256: sha, rank: 8, scale: 10))
            #expect(try Data(contentsOf: file) == bytes)
            let seen = try #require(StubURLProtocol.state.seen.first)
            #expect(seen.method == "GET")
            #expect(seen.path == "/v1/adapters/banking77")
            #expect(seen.headers["authorization"] == "Bearer secret-key")

            let missing = try await client().fetchAdapter("nope", to: file)
            #expect(missing == nil)
        }
    }
}
