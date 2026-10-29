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

    /// One distinct adapter in a row binding: its arrays, scale, and the rows it owns.
    struct RowGroup {
        var arrays: [String: MLXArray]
        var scale: Float
        var rows: MLXArray
    }

    /// Per-row binding for one EngineV2 forward (design 0004 section 3.1).
    struct Rows {
        /// Number of rows the forward's batch must have.
        var count: Int
        var groups: [RowGroup]
        /// Rows with no adapter; empty when every row has one.
        var baseRows: MLXArray?
        /// Maps the concatenation of the groups' rows then the base rows back to row order.
        var restore: MLXArray?
    }

    private let lock = NSLock()
    private var current: Bound?
    private var currentRows: Rows?
    private var faulted = false

    var bound: Bound? {
        get { lock.withLock { current } }
        set { lock.withLock { current = newValue } }
    }

    var rows: Rows? {
        get { lock.withLock { currentRows } }
        set { lock.withLock { currentRows = newValue } }
    }

    func raiseFault() { lock.withLock { faulted = true } }

    func takeFault() -> Bool {
        lock.withLock {
            defer { faulted = false }
            return faulted
        }
    }
}

protocol AdapterLayerProtocol: AnyObject {
    var adapterPath: String { get }
}

/// `scale * ((x @ a) @ b)`, cast back to the base output dtype.
private func lowRankTerm(
    _ x: MLXArray, arrays: [String: MLXArray], scale: Float, path: String, dtype: DType
) -> MLXArray? {
    guard let a = arrays[path + ".lora_a"], let b = arrays[path + ".lora_b"] else { return nil }
    return (scale * matmul(matmul(x, a), b)).asType(dtype)
}

/// Base output, plus the low-rank term for the rows that carry an adapter. A row
/// binding wins over the single binding. A base row is never touched: the output
/// is assembled from slices of `y` and `y + term`, and `y` is not mutated.
private func addLowRank(
    _ y: MLXArray, x: MLXArray, path: String, binding: AdapterBinding
) -> MLXArray {
    if let rows = binding.rows {
        guard x.dim(0) == rows.count else {
            binding.raiseFault()
            return y
        }
        if rows.groups.isEmpty { return y }
        if rows.groups.count == 1, rows.baseRows == nil {
            let group = rows.groups[0]
            guard let z = lowRankTerm(
                x, arrays: group.arrays, scale: group.scale, path: path, dtype: y.dtype)
            else { return y }
            return y + z
        }
        var pieces: [MLXArray] = []
        for group in rows.groups {
            let yk = y.take(group.rows, axis: 0)
            if let z = lowRankTerm(
                x.take(group.rows, axis: 0), arrays: group.arrays, scale: group.scale,
                path: path, dtype: y.dtype)
            {
                pieces.append(yk + z)
            } else {
                pieces.append(yk)
            }
        }
        if let baseRows = rows.baseRows { pieces.append(y.take(baseRows, axis: 0)) }
        guard let restore = rows.restore else { return y }
        return concatenated(pieces, axis: 0).take(restore, axis: 0)
    }
    guard let bound = binding.bound,
        let z = lowRankTerm(x, arrays: bound.arrays, scale: bound.scale, path: path, dtype: y.dtype)
    else { return y }
    return y + z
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
