// The uli-node commands: serve, and import-adapter (design 0004 section 6).

import Foundation
import Hummingbird
import MLXLMServer
import ULIMeasure
import ULINode

enum NodeCLI {
    static func run(_ arguments: [String]) async {
        do {
            let options = try NodeOptions.parse(arguments)
            switch options.command {
            case .serve: try await serve(options)
            case let .importAdapter(file, id): try await importAdapter(options, file: file, id: id)
            }
        } catch let error as NodeUsageError {
            fail("\(error.description)\n\(NodeOptions.usage)", code: 2)
        } catch {
            fail("\(error)", code: 1)
        }
    }

    private static func fail(_ message: String, code: Int32) -> Never {
        FileHandle.standardError.write(Data("uli-node: \(message)\n".utf8))
        exit(code)
    }

    /// The resident base, its adapter bank and the store, as `serve` and `import-adapter` need.
    private static func load(_ options: NodeOptions) async throws
        -> (base: BaseModel, bank: AdapterBank, store: AdapterStore)
    {
        let directory = URL(fileURLWithPath: options.modelDirectory)
        let info = try ModelProbe.probe(directory: directory)
        let base = try await BaseModel.load(directory: directory)
        let bank = try AdapterBank(base: base)
        let store = try AdapterStore(
            directory: URL(fileURLWithPath: options.adaptersDirectory), bank: bank,
            base: BaseIdentity(
                artifact: directory.lastPathComponent, revision: info.revision ?? "unknown",
                weightHash: info.weightHash))
        return (base, bank, store)
    }

    private static func serve(_ options: NodeOptions) async throws {
        let (base, bank, store) = try await load(options)
        let scheduler = try EngineScheduler(
            base: base, bank: bank, store: store,
            config: .init(kvBytes: options.kvMiB << 20), gate: .live())
        scheduler.start()
        let engine = NodeEngine(
            scheduler: scheduler, store: store, base: base, baseID: options.resolvedBaseID)
        let application = MLXServerApplication.buildApplication(
            service: MLXOpenAIService(engine: engine), host: options.host, port: options.port)
        print(
            "uli-node: serving \(options.resolvedBaseID) on http://\(options.host):\(options.port)")
        do {
            try await application.runService()
        } catch {
            await scheduler.stop()
            throw error
        }
        await scheduler.stop()
    }

    private static func importAdapter(_ options: NodeOptions, file: String, id: String) async throws {
        // Everything a validation failure can say is thrown before any model load below.
        let adapter = try AdapterStore.validate(id)
        let url = URL(fileURLWithPath: file)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw NodeUsageError(description: "no such file: \(file)")
        }
        let (_, _, store) = try await load(options)
        try store.importFile(
            url, id: adapter, config: AdapterConfig(rank: options.rank, scale: options.scale))
        print("uli-node: imported \(adapter) into \(options.adaptersDirectory)")
    }
}
