// Track I2. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// What the wrapped layers read on every forward pass: the bound low-rank
/// arrays, keyed by layer path plus `.lora_a` or `.lora_b`, and their scale.
/// `nil` means the base model alone. The bank is the only writer.
final class AdapterBinding: @unchecked Sendable {
    struct Bound {
        var arrays: [String: MLXArray]
        var scale: Float
    }

    private let lock = NSLock()
    private var current: Bound?

    var bound: Bound? {
        get { lock.withLock { current } }
        set { lock.withLock { current = newValue } }
    }
}

protocol AdapterLayerProtocol: AnyObject {
    var adapterPath: String { get }
}

/// Base output, plus `scale * ((x @ a) @ b)` when the binding holds a pair for
/// this layer. The low-rank term is cast back to the base output dtype.
private func addLowRank(
    _ y: MLXArray, x: MLXArray, path: String, binding: AdapterBinding
) -> MLXArray {
    guard let bound = binding.bound,
        let a = bound.arrays[path + ".lora_a"], let b = bound.arrays[path + ".lora_b"]
    else { return y }
    let z = matmul(matmul(x, a), b)
    return y + (bound.scale * z).asType(y.dtype)
}

/// Replaces a `QuantizedLinear`, sharing its arrays. Its low-rank arrays are
/// not module parameters, so `model.parameters()` keeps its keys.
final class AdapterQuantizedLinear: QuantizedLinear, AdapterLayerProtocol {
    let adapterPath: String
    let binding: AdapterBinding

    init(wrapping linear: QuantizedLinear, path: String, binding: AdapterBinding) {
        self.adapterPath = path
        self.binding = binding
        super.init(
            weight: linear.weight, bias: linear.bias, scales: linear.scales,
            biases: linear.biases, groupSize: linear.groupSize, bits: linear.bits,
            mode: linear.mode, globalScale: linear.globalScale)
        train(linear.training)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        addLowRank(super.callAsFunction(x), x: x, path: adapterPath, binding: binding)
    }
}

/// Replaces an unquantized `Linear`, sharing its arrays.
final class AdapterLinear: Linear, AdapterLayerProtocol {
    let adapterPath: String
    let binding: AdapterBinding

    init(wrapping linear: Linear, path: String, binding: AdapterBinding) {
        self.adapterPath = path
        self.binding = binding
        super.init(weight: linear.weight, bias: linear.bias)
        train(linear.training)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        addLowRank(super.callAsFunction(x), x: x, path: adapterPath, binding: binding)
    }
}
