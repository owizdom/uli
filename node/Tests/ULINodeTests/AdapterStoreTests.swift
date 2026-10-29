// Design 0004 section 11.2, N14 to N18: the adapter store, its file format and the
// LoRAContainer export.

import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import ULINode

extension NodeSuite {
    @Suite("AdapterStore")
    struct AdapterStoreTests {
        static let identity = BaseIdentity(artifact: "tiny", revision: "0", weightHash: "h")

        /// A temporary directory removed when the test ends.
        final class Scratch {
            let root: URL
            init() throws {
                root = FileManager.default.temporaryDirectory
                    .appendingPathComponent("uli-store-tests-\(UUID().uuidString)")
                try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            }
            deinit { try? FileManager.default.removeItem(at: root) }
            func dir(_ name: String) -> URL { root.appendingPathComponent(name) }
        }

        struct Env {
            let base: BaseModel
            let bank: AdapterBank
            let store: AdapterStore
        }

        /// A fresh tiny base, a bank on it, and a store over `directory`.
        static func env(
            _ directory: URL, maxResident: Int = 4, maxDiskBytes: Int = 4 << 30,
            identity: BaseIdentity = identity
        ) throws -> Env {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let store = try AdapterStore(
                directory: directory, bank: bank, base: identity,
                maxResident: maxResident, maxDiskBytes: maxDiskBytes)
            return Env(base: base, bank: bank, store: store)
        }

        /// A bank with no store, holding `adapters` (id, seed), each saved as M0 file
        /// `<dir>/<id>.safetensors`.
        static func source(_ adapters: [(String, UInt64)], in dir: URL) throws
            -> (bank: AdapterBank, files: [String: URL])
        {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let bank = try AdapterBank(base: try Tiny.makeBase())
            var files: [String: URL] = [:]
            for (id, seed) in adapters {
                try RowFixtures.makeAdapter(bank, id: id, seed: seed, bSeed: seed + 10)
                let url = dir.appendingPathComponent("\(id).safetensors")
                try bank.save(AdapterID(id), to: url)
                files[id] = url
            }
            return (bank, files)
        }

        static func sidecarURL(_ root: URL, _ id: String) -> URL {
            root.appendingPathComponent(id).appendingPathComponent("adapter.json")
        }

        static func weightsURL(_ root: URL, _ id: String) -> URL {
            root.appendingPathComponent(id).appendingPathComponent("adapter.safetensors")
        }

        static func readSidecar(_ root: URL, _ id: String) throws -> [String: Any] {
            let data = try Data(contentsOf: sidecarURL(root, id))
            return try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        }

        static func writeSidecar(_ json: [String: Any], _ root: URL, _ id: String) throws {
            let data = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
            try data.write(to: sidecarURL(root, id))
        }

        static func sha256(_ url: URL) throws -> String {
            SHA256.hash(data: try Data(contentsOf: url)).map { String(format: "%02x", $0) }.joined()
        }

        static func fileBytes(_ url: URL) throws -> Int {
            try #require(
                try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int)
        }

        static func failure(_ body: () throws -> Void) -> Error? {
            do {
                try body()
                return nil
            } catch {
                return error
            }
        }

        static func isInvalidID(_ error: Error?) -> Bool {
            if let uli = error as? ULIError, case .invalidAdapterID = uli { return true }
            return false
        }

        /// Expects `ULIError.adapterFile` whose message contains `word`.
        static func expectAdapterFile(
            _ error: Error?, naming word: String, sourceLocation: SourceLocation = #_sourceLocation
        ) {
            guard let error else {
                Issue.record("expected adapterFile naming \(word), nothing was thrown", sourceLocation: sourceLocation)
                return
            }
            if case ULIError.adapterFile(let message) = error {
                #expect(
                    message.contains(word), "adapterFile message \"\(message)\" must name \(word)",
                    sourceLocation: sourceLocation)
            } else {
                Issue.record("expected adapterFile naming \(word), got \(error)", sourceLocation: sourceLocation)
            }
        }

        // MARK: N14

        @Test("N14_importThenAcquireRoundTripsBitwiseWithSidecar")
        func n14() throws {
            let scratch = try Scratch()
            let (srcBank, files) = try Self.source([("x", 1)], in: scratch.dir("src"))
            let id = AdapterID("x")
            let storeDir = scratch.dir("store")

            let first = try Self.env(storeDir)
            try first.store.importFile(files["x"]!, id: id, config: AdapterConfig())

            let second = try Self.env(storeDir)
            try second.store.acquire(id)
            let want = try srcBank.parameters(of: id)
            let got = try second.bank.parameters(of: id)
            try #require(Set(got.keys) == Set(want.keys))
            for (key, array) in want {
                #expect(Tiny.same(got[key]!, array), "\(key) is not bitwise equal after the round trip")
            }

            let json = try Self.readSidecar(storeDir, "x")
            #expect(json["format"] as? String == "uli-adapter")
            #expect(json["version"] as? Int == 1)
            #expect(json["id"] as? String == "x")
            #expect(json["rank"] as? Int == 8)
            #expect((json["scale"] as? NSNumber)?.doubleValue == 10.0)
            #expect(json["targets"] as? [String] == AdapterConfig.v1Targets)
            #expect(json["dtype"] as? String == "float32")
            #expect(json["origin"] as? String == "local")
            let stored = Self.weightsURL(storeDir, "x")
            #expect(json["sha256"] as? String == (try Self.sha256(stored)))
            #expect(json["bytes"] as? Int == (try Self.fileBytes(stored)))
            let baseJSON = json["base"] as? [String: Any]
            #expect(baseJSON?["artifact"] as? String == "tiny")
            #expect(baseJSON?["revision"] as? String == "0")
            #expect(baseJSON?["weightHash"] as? String == "h")
        }

        // MARK: N15

        /// Imports a valid X into `<scratch>/<name>` and returns that store directory.
        static func seededStore(_ scratch: Scratch, _ name: String) throws -> (URL, URL) {
            let (_, files) = try source([("x", 1)], in: scratch.dir("src-\(name)"))
            let storeDir = scratch.dir(name)
            let seed = try env(storeDir)
            try seed.store.importFile(files["x"]!, id: AdapterID("x"), config: AdapterConfig())
            return (storeDir, files["x"]!)
        }

        /// A fresh store and bank over `storeDir`, then `acquire("x")`.
        static func acquireFresh(_ storeDir: URL) -> Error? {
            failure {
                let fresh = try env(storeDir)
                try fresh.store.acquire(AdapterID("x"))
            }
        }

        @Test("N15a_flippedByteNamesSha256")
        func n15a() throws {
            let scratch = try Scratch()
            let (storeDir, _) = try Self.seededStore(scratch, "a")
            let url = Self.weightsURL(storeDir, "x")
            var data = try Data(contentsOf: url)
            data[data.count - 1] ^= 0xFF
            try data.write(to: url)
            Self.expectAdapterFile(Self.acquireFresh(storeDir), naming: "sha256")
        }

        @Test("N15b_otherWeightHashNamesBase")
        func n15b() throws {
            let scratch = try Scratch()
            let (storeDir, _) = try Self.seededStore(scratch, "b")
            var json = try Self.readSidecar(storeDir, "x")
            var base = try #require(json["base"] as? [String: Any])
            base["weightHash"] = "other"
            json["base"] = base
            try Self.writeSidecar(json, storeDir, "x")
            Self.expectAdapterFile(Self.acquireFresh(storeDir), naming: "base")
        }

        @Test("N15c_sidecarRank4NamesShape")
        func n15c() throws {
            let scratch = try Scratch()
            let (storeDir, _) = try Self.seededStore(scratch, "c")
            var json = try Self.readSidecar(storeDir, "x")
            json["rank"] = 4
            try Self.writeSidecar(json, storeDir, "x")
            Self.expectAdapterFile(Self.acquireFresh(storeDir), naming: "shape")
        }

        @Test("N15d_oneNaNNamesFinite")
        func n15d() throws {
            let scratch = try Scratch()
            let (srcBank, _) = try Self.source([("x", 1)], in: scratch.dir("src"))
            var arrays = try srcBank.parameters(of: AdapterID("x"))
            let key = try #require(arrays.keys.sorted().first { $0.hasSuffix(".lora_b") })
            let original = arrays[key]!
            var values = original.asArray(Float.self)
            values[0] = .nan
            arrays[key] = MLXArray(values, original.shape)
            let poisoned = scratch.dir("src").appendingPathComponent("nan.safetensors")
            try MLX.save(arrays: arrays, url: poisoned)

            // The file's sha256 is taken at import, so only the finite check can catch it.
            let storeDir = scratch.dir("d")
            let error = Self.failure {
                let e = try Self.env(storeDir)
                try e.store.importFile(poisoned, id: AdapterID("x"), config: AdapterConfig())
                let fresh = try Self.env(storeDir)
                try fresh.store.acquire(AdapterID("x"))
            }
            Self.expectAdapterFile(error, naming: "finite")
        }

        @Test("N15f_float16ArraysNameDtype")
        func n15f() throws {
            let scratch = try Scratch()
            let (srcBank, _) = try Self.source([("x", 1)], in: scratch.dir("src"))
            let half = try srcBank.parameters(of: AdapterID("x")).mapValues { $0.asType(.float16) }
            let file = scratch.dir("src").appendingPathComponent("half.safetensors")
            try MLX.save(arrays: half, url: file)

            let storeDir = scratch.dir("f")
            let error = Self.failure {
                let e = try Self.env(storeDir)
                try e.store.importFile(file, id: AdapterID("x"), config: AdapterConfig())
            }
            Self.expectAdapterFile(error, naming: "dtype")
            #expect(
                !FileManager.default.fileExists(atPath: storeDir.appendingPathComponent("x").path),
                "nothing may be stored for a rejected import")
        }

        @Test("N15g_missingWeightsNameSha256")
        func n15g() throws {
            let scratch = try Scratch()
            let (storeDir, _) = try Self.seededStore(scratch, "g")
            try FileManager.default.removeItem(at: Self.weightsURL(storeDir, "x"))
            Self.expectAdapterFile(Self.acquireFresh(storeDir), naming: "sha256")
        }

        @Test("N15e_traversalIDIsInvalid")
        func n15e() throws {
            let scratch = try Scratch()
            let (_, files) = try Self.source([("x", 1)], in: scratch.dir("src"))
            let error = Self.failure { _ = try AdapterStore.validate("../x") }
            if Self.isInvalidID(error) {
            } else {
                Issue.record("validate(\"../x\") must throw invalidAdapterID, got \(String(describing: error))")
            }

            let storeDir = scratch.dir("e")
            let imported = Self.failure {
                let e = try Self.env(storeDir)
                try e.store.importFile(files["x"]!, id: AdapterID("../x"), config: AdapterConfig())
            }
            if Self.isInvalidID(imported) {
            } else {
                Issue.record("importFile with id ../x must throw invalidAdapterID, got \(String(describing: imported))")
            }
            #expect(
                !FileManager.default.fileExists(atPath: scratch.root.appendingPathComponent("x").path),
                "nothing may be written outside the store")
        }

        // MARK: N16

        @Test("N16a_evictsLeastRecentlyReleased")
        func n16a() throws {
            let scratch = try Scratch()
            let (_, files) = try Self.source([("a", 1), ("b", 2), ("c", 3)], in: scratch.dir("src"))
            let storeDir = scratch.dir("store")
            let seed = try Self.env(storeDir)
            for name in ["a", "b", "c"] {
                try seed.store.importFile(files[name]!, id: AdapterID(name), config: AdapterConfig())
            }

            let e = try Self.env(storeDir, maxResident: 2)
            let a = AdapterID("a"), b = AdapterID("b"), c = AdapterID("c")
            try e.store.acquire(a)
            e.store.release(a)
            try e.store.acquire(b)
            e.store.release(b)
            try e.store.acquire(c)
            #expect(Set(e.store.residentIDs) == [b, c])
            #expect(Set(e.store.storedIDs) == [a, b, c], "evicting from memory never touches disk")
        }

        @Test("N16b_allPinnedThrowsCacheFull")
        func n16b() throws {
            let scratch = try Scratch()
            let (_, files) = try Self.source([("a", 1), ("b", 2), ("c", 3)], in: scratch.dir("src"))
            let storeDir = scratch.dir("store")
            let seed = try Self.env(storeDir)
            for name in ["a", "b", "c"] {
                try seed.store.importFile(files[name]!, id: AdapterID(name), config: AdapterConfig())
            }

            let e = try Self.env(storeDir, maxResident: 2)
            let a = AdapterID("a"), b = AdapterID("b"), c = AdapterID("c")
            try e.store.acquire(a)
            try e.store.acquire(b)
            #expect(throws: ULIError.adapterCacheFull) { try e.store.acquire(c) }
            #expect(Set(e.store.residentIDs) == [a, b])
        }

        // MARK: N17

        @Test("N17a_hubAdaptersEvictLeastRecentlyUsedWhenDiskIsFull")
        func n17a() throws {
            let scratch = try Scratch()
            let (_, files) = try Self.source([("h1", 1), ("h2", 2), ("h3", 3)], in: scratch.dir("src"))
            let one = try Self.fileBytes(files["h1"]!)
            let storeDir = scratch.dir("store")
            let e = try Self.env(storeDir, maxDiskBytes: one * 5 / 2)
            let h1 = AdapterID("h1"), h2 = AdapterID("h2"), h3 = AdapterID("h3")

            try e.store.importFile(files["h1"]!, id: h1, config: AdapterConfig(), origin: .hub)
            try e.store.importFile(files["h2"]!, id: h2, config: AdapterConfig(), origin: .hub)
            try e.store.acquire(h1)
            e.store.release(h1)
            try e.store.importFile(files["h3"]!, id: h3, config: AdapterConfig(), origin: .hub)

            #expect(Set(e.store.storedIDs) == [h1, h3])
            #expect(
                !FileManager.default.fileExists(
                    atPath: storeDir.appendingPathComponent("h2").path), "h2 must be removed from disk")
            #expect(FileManager.default.fileExists(atPath: Self.weightsURL(storeDir, "h1").path))
            #expect(FileManager.default.fileExists(atPath: Self.weightsURL(storeDir, "h3").path))
        }

        @Test("N17b_localAdaptersAreNeverEvictedAndTheImportThatDoesNotFitFails")
        func n17b() throws {
            let scratch = try Scratch()
            let (_, files) = try Self.source([("l1", 1), ("l2", 2), ("l3", 3)], in: scratch.dir("src"))
            let one = try Self.fileBytes(files["l1"]!)
            let storeDir = scratch.dir("store")
            let e = try Self.env(storeDir, maxDiskBytes: one * 5 / 2)
            let l1 = AdapterID("l1"), l2 = AdapterID("l2"), l3 = AdapterID("l3")

            try e.store.importFile(files["l1"]!, id: l1, config: AdapterConfig())
            try e.store.importFile(files["l2"]!, id: l2, config: AdapterConfig())
            #expect(throws: ULIError.adapterStoreFull) {
                try e.store.importFile(files["l3"]!, id: l3, config: AdapterConfig())
            }
            #expect(Set(e.store.storedIDs) == [l1, l2])
            #expect(FileManager.default.fileExists(atPath: Self.weightsURL(storeDir, "l1").path))
            #expect(FileManager.default.fileExists(atPath: Self.weightsURL(storeDir, "l2").path))
        }

        // MARK: N18

        @Test("N18_exportedContainerReproducesUliLogits")
        func n18() throws {
            let scratch = try Scratch()
            let (_, files) = try Self.source([("x", 1)], in: scratch.dir("src"))
            let id = AdapterID("x")
            let e = try Self.env(scratch.dir("store"))
            try e.store.importFile(files["x"]!, id: id, config: AdapterConfig())
            try e.store.acquire(id)

            let out = scratch.dir("export")
            try e.store.exportLoRAContainer(id, to: out)

            let configData = try Data(contentsOf: out.appendingPathComponent("adapter_config.json"))
            let json = try #require(try JSONSerialization.jsonObject(with: configData) as? [String: Any])
            let layerCount = e.base.model.loraLayers.count
            #expect(json["num_layers"] as? Int == layerCount)
            #expect(json["fine_tune_type"] as? String == "lora")
            let parameters = try #require(json["lora_parameters"] as? [String: Any])
            #expect(parameters["keys"] as? [String] == AdapterConfig.v1Targets)
            #expect(parameters["rank"] as? Int == 8)
            #expect((parameters["scale"] as? NSNumber)?.doubleValue == 10.0)
            try #require(
                FileManager.default.fileExists(
                    atPath: out.appendingPathComponent("adapters.safetensors").path))

            // Upstream: a second tiny base with the same seed and no uli layer on it.
            let upstreamBase = try Tiny.makeBase()
            let container = try LoRAContainer.from(directory: out)
            try container.load(into: upstreamBase.model)

            let uliBank = e.bank
            let arrays = try uliBank.parameters(of: id)
            for i in 0 ..< 6 {
                let tokens = Tiny.prompt(i)
                let upstream = Tiny.logits(upstreamBase, tokens)
                let uli = uliBank.withBound(id, arrays: arrays) { Tiny.logits(e.base, tokens) }
                let diff = Tiny.maxAbsDiff(upstream, uli)
                #expect(diff <= 1e-5, "prompt \(i): logits differ by \(diff)")
            }
        }
    }
}
