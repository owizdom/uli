// Design 0005 section 10.6, NH5 and NH6: the uli-node executable's hub options and the adapter
// fetch on a cache miss.
//
// Both need the `uli-node` module. The target ULINodeHubTests declares it as a dependency, with
// MLXLMServer, Hummingbird and HummingbirdTesting, for these tests to run. Without it each test
// records an issue saying so.
//
// Symbols assumed beyond design 0005 section 8:
//   NodeEngine.init(scheduler:store:base:baseID:hub:) with `hub: (any HubTransport)?`
//   NodeOptions fields `hub: String?`, `nodeID: String`, `advertise: String?`, `jobs: String`,
//   read here by reflection so that only the flag spellings are fixed.

import Foundation
import Testing

@testable import ULINode

#if canImport(uli_node) && canImport(HummingbirdTesting) && canImport(MLXLMServer)
    import Hummingbird
    import HummingbirdTesting
    import MLX
    import MLXLMCommon

    @testable import MLXLMServer
    @testable import uli_node

    private func optionStrings(_ options: NodeOptions) -> [String: String?] {
        var out: [String: String?] = [:]
        for child in Mirror(reflecting: options).children {
            guard let label = child.label else { continue }
            if let text = child.value as? String {
                out[label] = text
            } else if Mirror(reflecting: child.value).displayStyle == .optional {
                out[label] = (Mirror(reflecting: child.value).children.first?.value as? String)
            }
        }
        return out
    }

    private func chatBody(model: String) -> ByteBuffer {
        ByteBuffer(
            string: #"{"model":"\#(model)","messages":[{"role":"user","content":"hello tiny"}],"max_tokens":4}"#)
    }

    extension HubSuite {
        @Suite("HubNode", .serialized)
        struct HubNodeTests {
            @Test("NH5_cacheMissFetchesTheAdapterFromTheHub")
            func nh5() async throws {
                try await HubRig.with { rig in
                    let id = AdapterID("x")
                    try rig.bank.create(id, config: HubTiny.adapterConfig, seed: 11)
                    let file = rig.root.appendingPathComponent("source.safetensors")
                    try rig.bank.save(id, to: file)
                    try rig.bank.remove(id)
                    let bytes = try Data(contentsOf: file)
                    let sha = HubData.sha256(bytes)
                    let info = HubAdapterInfo(sha256: sha, rank: 4, scale: 10)
                    rig.hub.setAdapterFile("x", bytes: bytes, info: info)
                    rig.hub.setAdapterFile(
                        "z", bytes: bytes,
                        info: HubAdapterInfo(sha256: String(repeating: "0", count: 64), rank: 4, scale: 10))

                    let engine = NodeEngine(
                        scheduler: rig.scheduler, store: rig.store, base: rig.base, baseID: "tiny",
                        hub: rig.hub)
                    let application = MLXServerApplication.buildApplication(
                        service: MLXOpenAIService(engine: engine), host: "127.0.0.1", port: 0)

                    try await application.test(.router) { client in
                        try await client.execute(
                            uri: "/v1/chat/completions", method: .post,
                            headers: [.contentType: "application/json"], body: chatBody(model: "tiny:x")
                        ) { response in
                            #expect(response.status == .ok)
                        }
                        #expect(rig.store.storedIDs == [id])
                        let sidecar = rig.adapters.appendingPathComponent("x/adapter.json")
                        let json = try #require(
                            try JSONSerialization.jsonObject(with: Data(contentsOf: sidecar)) as? [String: Any])
                        #expect(json["origin"] as? String == "hub")
                        #expect(rig.hub.adapterFetches == ["x"])

                        try await client.execute(
                            uri: "/v1/chat/completions", method: .post,
                            headers: [.contentType: "application/json"], body: chatBody(model: "tiny:x")
                        ) { response in
                            #expect(response.status == .ok)
                        }
                        #expect(rig.hub.adapterFetches == ["x"])

                        try await client.execute(
                            uri: "/v1/chat/completions", method: .post,
                            headers: [.contentType: "application/json"], body: chatBody(model: "tiny:y")
                        ) { response in
                            #expect(response.status == .notFound)
                            #expect(String(buffer: response.body).contains("adapter_not_found"))
                        }
                        #expect(!rig.store.storedIDs.contains(AdapterID("y")))

                        try await client.execute(
                            uri: "/v1/chat/completions", method: .post,
                            headers: [.contentType: "application/json"], body: chatBody(model: "tiny:z")
                        ) { response in
                            #expect(response.status == .badGateway)
                            #expect(String(buffer: response.body).contains("adapter_fetch_failed"))
                        }
                        #expect(rig.store.storedIDs == [id])
                    }
                }
            }

            @Test("NH6_hubOptionsParseAndStayOptional")
            func nh6() throws {
                let parsed = try NodeOptions.parse([
                    "serve", "--hub", "http://hub.local:8080", "--node-id", "mac",
                    "--advertise", "http://mac.local:8081", "--jobs", "/tmp/uli-jobs",
                ])
                let fields = optionStrings(parsed)
                #expect(fields["hub"] == .some("http://hub.local:8080"))
                #expect(fields["nodeID"] == .some("mac"))
                #expect(fields["advertise"] == .some("http://mac.local:8081"))
                #expect(fields["jobs"] == .some("/tmp/uli-jobs"))

                #expect(throws: NodeUsageError.self) {
                    _ = try NodeOptions.parse(["serve", "--hub", "http://hub.local:8080", "--node-id", "A/B"])
                }

                let plain = try NodeOptions.parse(["serve"])
                let plainFields = optionStrings(plain)
                #expect(plainFields.keys.contains("hub"), "NodeOptions has no hub field")
                #expect(plainFields["hub"] == .some(nil))
                #expect(plain == (try NodeOptions.parse([])))
            }
        }
    }
#else
    extension HubSuite {
        @Suite("HubNode", .serialized)
        struct HubNodeTests {
            @Test("NH5_cacheMissFetchesTheAdapterFromTheHub")
            func nh5() {
                Issue.record(
                    "ULINodeHubTests cannot import uli_node: add the uli-node, MLXLMServer, Hummingbird and HummingbirdTesting dependencies to the target")
            }

            @Test("NH6_hubOptionsParseAndStayOptional")
            func nh6() {
                Issue.record(
                    "ULINodeHubTests cannot import uli_node: add the uli-node dependency to the target")
            }
        }
    }
#endif
