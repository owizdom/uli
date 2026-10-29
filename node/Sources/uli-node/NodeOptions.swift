// Command-line options for uli-node (design 0004 section 6).

import Foundation
import ULINode

/// A usage error: bad flag, missing value, missing argument.
struct NodeUsageError: Error, CustomStringConvertible {
    var description: String
}

struct NodeOptions: Equatable {
    enum Command: Equatable {
        case serve
        case importAdapter(file: String, id: String)
    }

    static let usage = """
        usage: uli-node [serve] [--model DIR] [--base-id ID] [--host HOST] [--port N] \
        [--adapters DIR] [--kv-mib N] [--hub URL] [--node-id ID] [--advertise URL] [--jobs DIR]
               uli-node import-adapter FILE --id ID [--model DIR] [--adapters DIR] \
        [--rank N] [--scale X]
        """

    var command: Command = .serve
    /// Loopback unless the operator asks otherwise. The node has no auth.
    var host: String = "127.0.0.1"
    var port: Int = 8080
    var modelDirectory: String = NodeOptions.defaultModelDirectory
    /// The name clients use for the base. Defaults to the model directory's name.
    var baseID: String?
    var adaptersDirectory: String = NodeOptions.defaultAdaptersDirectory
    var kvMiB: Int = 768
    var rank: Int = 8
    var scale: Float = 10
    /// The hub to register with. Without it the node serves alone.
    var hub: String?
    /// The name the hub knows this node by.
    var nodeID: String = NodeOptions.defaultNodeID
    /// The URL the hub reaches this node at; defaults to `http://<host>:<port>`.
    var advertise: String?
    var jobs: String = NodeOptions.defaultJobsDirectory

    static var defaultModelDirectory: String {
        NSHomeDirectory() + "/.uli/models/Qwen3.5-9B-MLX-4bit-mtp"
    }
    static var defaultAdaptersDirectory: String { NSHomeDirectory() + "/.uli/node/adapters" }
    static var defaultJobsDirectory: String { NSHomeDirectory() + "/.uli/node/jobs" }

    /// The host name, lowercased, with every character outside `a-z0-9._-` replaced by `-`.
    static var defaultNodeID: String {
        let mapped = ProcessInfo.processInfo.hostName.lowercased().map { c -> Character in
            c.isASCII && (c.isLowercase || c.isNumber || c == "." || c == "_" || c == "-") ? c : "-"
        }
        let id = String(mapped.drop { $0 == "." || $0 == "_" || $0 == "-" }.prefix(64))
        return id.isEmpty ? "node" : id
    }

    /// `^[a-z0-9][a-z0-9._-]{0,63}$`, so an id is one safe path segment in the hub's URLs.
    static func isValidNodeID(_ id: String) -> Bool {
        (try? AdapterStore.validate(id)) != nil
    }

    /// The URL the hub uses to reach this node.
    var advertisedURL: String { advertise ?? "http://\(host):\(port)" }

    /// The base id clients see: `--base-id`, else the model directory's last component.
    var resolvedBaseID: String {
        baseID ?? URL(fileURLWithPath: modelDirectory).lastPathComponent
    }

    static func parse(_ arguments: [String]) throws -> NodeOptions {
        var options = NodeOptions()
        var rest = arguments[...]
        var id: String?
        var file: String?
        var isImport = false
        if let first = rest.first, !first.hasPrefix("-") {
            switch first {
            case "serve": rest = rest.dropFirst()
            case "import-adapter":
                isImport = true
                rest = rest.dropFirst()
            default: throw NodeUsageError(description: "unknown command '\(first)'")
            }
        }
        func value(_ flag: String, _ iterator: inout ArraySlice<String>.Iterator) throws -> String {
            guard let v = iterator.next() else {
                throw NodeUsageError(description: "\(flag) needs a value")
            }
            return v
        }
        func number<T: LosslessStringConvertible>(_ flag: String, _ text: String) throws -> T {
            guard let n = T(text) else {
                throw NodeUsageError(description: "\(flag) needs a number, got '\(text)'")
            }
            return n
        }
        var iterator = rest.makeIterator()
        while let argument = iterator.next() {
            switch argument {
            case "--host": options.host = try value(argument, &iterator)
            case "--port": options.port = try number(argument, try value(argument, &iterator))
            case "--model": options.modelDirectory = try value(argument, &iterator)
            case "--base-id": options.baseID = try value(argument, &iterator)
            case "--adapters": options.adaptersDirectory = try value(argument, &iterator)
            case "--kv-mib": options.kvMiB = try number(argument, try value(argument, &iterator))
            case "--rank": options.rank = try number(argument, try value(argument, &iterator))
            case "--scale": options.scale = try number(argument, try value(argument, &iterator))
            case "--hub": options.hub = try value(argument, &iterator)
            case "--node-id": options.nodeID = try value(argument, &iterator)
            case "--advertise": options.advertise = try value(argument, &iterator)
            case "--jobs": options.jobs = try value(argument, &iterator)
            case "--id" where isImport: id = try value(argument, &iterator)
            case _ where isImport && !argument.hasPrefix("-") && file == nil: file = argument
            default: throw NodeUsageError(description: "unexpected argument '\(argument)'")
            }
        }
        guard (0 ... 65535).contains(options.port) else {
            throw NodeUsageError(description: "--port must be 0 to 65535")
        }
        guard options.kvMiB > 0 else { throw NodeUsageError(description: "--kv-mib must be positive") }
        if isImport {
            guard let file else { throw NodeUsageError(description: "import-adapter needs a FILE") }
            guard let id else { throw NodeUsageError(description: "import-adapter needs --id") }
            options.command = .importAdapter(file: file, id: id)
        }
        guard isValidNodeID(options.nodeID) else {
            throw NodeUsageError(description: "--node-id must match [a-z0-9][a-z0-9._-]{0,63}")
        }
        if let hub = options.hub, URL(string: hub)?.host == nil {
            throw NodeUsageError(description: "--hub needs a URL such as http://127.0.0.1:8080")
        }
        if let baseID = options.baseID, baseID.isEmpty || baseID.contains(":") {
            throw NodeUsageError(description: "--base-id must be non-empty and contain no ':'")
        }
        return options
    }
}
