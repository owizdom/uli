// swift-tools-version: 6.2

import Foundation
import PackageDescription

// The uli node. Seams: docs/design/0001-node-m0-seams.md.
// Run scripts/bootstrap.sh first: it builds ../vendor/mlx-swift-lm and
// ../vendor/mlx.metallib from the pins plus patches/mlx-swift-lm.
//
// Inside the patched Darkbloom provider (design 0006 section 10.2) the provider is the root
// and scripts/bootstrap-provider.sh sets ULI_MLX_SWIFT_LM_PATH and ULI_MLX_SWIFT_PATH to the
// provider's own checkouts, so SwiftPM sees one location per package identity. With both
// unset the node builds exactly as before.
func environmentPath(_ name: String) -> String? {
    guard let value = ProcessInfo.processInfo.environment[name], !value.isEmpty else { return nil }
    return value
}

// Inside the provider build, take no package traits, as the provider does
// (`traits: []`), so linking the node enables no engine feature the provider
// leaves off.
let mlxSwiftLM: Package.Dependency
if let path = environmentPath("ULI_MLX_SWIFT_LM_PATH") {
    mlxSwiftLM = .package(path: path, traits: [])
} else {
    mlxSwiftLM = .package(path: "../vendor/mlx-swift-lm")
}

let mlxSwift: Package.Dependency
if let path = environmentPath("ULI_MLX_SWIFT_PATH") {
    mlxSwift = .package(path: path)
} else {
    // The commit mlx-swift-lm resolves at its pin; declared here so the
    // node can import MLX, MLXNN and MLXOptimizers directly.
    mlxSwift = .package(
        url: "https://github.com/Layr-Labs/mlx-swift.git",
        revision: "eedca444432296c52d02b2595564ada936131633")
}

let package = Package(
    name: "uli-node",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "ULINode", targets: ["ULINode"]),
        .executable(name: "uli-bench", targets: ["uli-bench"]),
        .executable(name: "uli-node", targets: ["uli-node"]),
    ],
    dependencies: [
        mlxSwiftLM,
        mlxSwift,
        // The tokenizer behind #huggingFaceTokenizerLoader, at the version
        // mlx-swift-lm resolves at its pin.
        .package(url: "https://github.com/huggingface/swift-transformers.git", exact: "1.3.3"),
        // The HTTP server library behind MLXLMServer, at the version uli's lock file holds.
        .package(url: "https://github.com/hummingbird-project/hummingbird.git", from: "2.23.0"),
    ],
    targets: [
        .target(
            name: "ULINode",
            dependencies: [
                "ULIMeasure",
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]),
        // Evidence bundles, sampler, statistics: design 0002. No model dependency.
        .target(
            name: "ULIMeasure",
            dependencies: [.product(name: "MLX", package: "mlx-swift")]),
        .executableTarget(
            name: "uli-bench",
            dependencies: [
                "ULINode", "ULIMeasure",
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
            ]),
        // The HTTP server (design 0004 section 6).
        .executableTarget(
            name: "uli-node",
            dependencies: [
                "ULINode", "ULIMeasure",
                .product(name: "MLXLMServer", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Hummingbird", package: "hummingbird"),
            ]),
        // Fast tests on a tiny random Qwen3.5. Run through scripts/test-node.sh.
        .testTarget(
            name: "ULINodeTests",
            dependencies: [
                "ULINode",
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXOptimizers", package: "mlx-swift"),
            ]),
        // Acceptance tests A3 and A5 on the real artifact in ~/.uli/models/.
        .testTarget(
            name: "ULIAcceptanceTests",
            dependencies: [
                "ULINode",
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLX", package: "mlx-swift"),
            ]),
        // HTTP tests (design 0004 section 11.5), in process over a tiny base.
        .testTarget(
            name: "ULINodeHTTPTests",
            dependencies: [
                "ULINode",
                "uli-node",
                .product(name: "MLXLMServer", package: "mlx-swift-lm"),
                .product(name: "Hummingbird", package: "hummingbird"),
                .product(name: "HummingbirdTesting", package: "hummingbird"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLX", package: "mlx-swift"),
            ]),
        // Job lifecycle and hub client tests (design 0005 section 10.6), over a fake hub.
        .testTarget(
            name: "ULINodeHubTests",
            dependencies: [
                "ULINode",
                "uli-node",
                .product(name: "MLXLMServer", package: "mlx-swift-lm"),
                .product(name: "Hummingbird", package: "hummingbird"),
                .product(name: "HummingbirdTesting", package: "hummingbird"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]),
        .testTarget(name: "ULIMeasureTests", dependencies: ["ULIMeasure"]),
    ]
)
