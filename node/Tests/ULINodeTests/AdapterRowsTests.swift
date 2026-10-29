// Design 0004 section 11.2, N8 to N12: per-row adapter binding in the wrapped layers.
// N13 (the existing ULINodeTests suites pass unchanged) is the rest of this target.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import ULINode

/// Adapters X and Y of design 0004 section 11.2, shared with AdapterStoreTests.
enum RowFixtures {
    static let config = AdapterConfig()

    /// `create(seed:)`, then every `lora_b` replaced by uniform values in [-0.01, 0.01]
    /// drawn from `bSeed`, one split key per array in sorted key order.
    static func makeAdapter(
        _ bank: AdapterBank, id: String, seed: UInt64, bSeed: UInt64
    ) throws {
        let adapter = AdapterID(id)
        try bank.create(adapter, config: config, seed: seed)
        var arrays = try bank.parameters(of: adapter)
        let keys = arrays.keys.filter { $0.hasSuffix(".lora_b") }.sorted()
        let splits = MLXRandom.split(key: MLXRandom.key(bSeed), into: keys.count)
        let low: Float = -0.01
        let high: Float = 0.01
        for (key, split) in zip(keys, splits) {
            arrays[key] = MLXRandom.uniform(low: low, high: high, arrays[key]!.shape, key: split)
        }
        eval(Array(arrays.values))
        try bank.replace(adapter, arrays: arrays)
    }

    static func makeX(_ bank: AdapterBank, id: String = "x") throws {
        try makeAdapter(bank, id: id, seed: 1, bSeed: 11)
    }

    static func makeY(_ bank: AdapterBank, id: String = "y") throws {
        try makeAdapter(bank, id: id, seed: 2, bSeed: 12)
    }
}

extension NodeSuite {
    @Suite("AdapterRows")
    struct AdapterRowsTests {
        static let path = "model.layers.3.self_attn.q_proj"
        static let key = "layers.3.self_attn.q_proj"
        static let inputDims = 128

        /// Layer 3 of the tiny model is its one full-attention layer.
        static func fixture() throws -> (
            bank: AdapterBank, unwrapped: QuantizedLinear, wrapped: QuantizedLinear
        ) {
            let base = try Tiny.makeBase()
            let found = try #require(Tiny.targetModules(base)[path] as? QuantizedLinear)
            let bank = try AdapterBank(base: base)
            let after = try #require(Tiny.targetModules(base)[path] as? QuantizedLinear)
            try #require(after !== found, "the bank must have wrapped \(path)")
            return (bank, found, after)
        }

        /// MLXRandom.normal with seed 3, cast to the layer's input dtype.
        static func input(_ layer: QuantizedLinear, batch: Int, length: Int) -> MLXArray {
            let x = MLXRandom.normal([batch, length, inputDims], key: MLXRandom.key(3))
                .asType(layer.scales.dtype)
            eval(x)
            return x
        }

        static func lowRank(_ bank: AdapterBank, _ id: String) throws -> (MLXArray, MLXArray) {
            let arrays = try bank.parameters(of: AdapterID(id))
            return (try #require(arrays[key + ".lora_a"]), try #require(arrays[key + ".lora_b"]))
        }

        /// `y[r] + (10 * ((x[r] @ A) @ B)).asType(y.dtype)`, the term computed on a
        /// `[1, L, in]` slice.
        static func singleRow(
            y: MLXArray, x: MLXArray, row r: Int, a: MLXArray, b: MLXArray
        ) -> MLXArray {
            let slice = x[r ..< (r + 1)]
            let term = (Float(10) * matmul(matmul(slice, a), b)).asType(y.dtype)
            let out = y[r ..< (r + 1)] + term
            eval(out)
            return out
        }

        static func row(_ a: MLXArray, _ r: Int) -> MLXArray { a[r ..< (r + 1)] }

        @Test("N8_mixedRowsMatchBaseAndSingleRowFormula")
        func n8() throws {
            let (bank, unwrapped, wrapped) = try Self.fixture()
            try RowFixtures.makeX(bank)
            try RowFixtures.makeY(bank)
            let x = Self.input(unwrapped, batch: 4, length: 1)
            let y = unwrapped(x)
            eval(y)

            try bank.bindRows([nil, AdapterID("x"), nil, AdapterID("y")])
            let out = wrapped(x)
            eval(out)
            bank.clearRows()

            try #require(out.shape == y.shape)
            #expect(Tiny.same(Self.row(out, 0), Self.row(y, 0)), "row 0 must be the base, bit for bit")
            #expect(Tiny.same(Self.row(out, 2), Self.row(y, 2)), "row 2 must be the base, bit for bit")
            let (ax, bx) = try Self.lowRank(bank, "x")
            let (ay, by) = try Self.lowRank(bank, "y")
            #expect(
                Tiny.same(Self.row(out, 1), Self.singleRow(y: y, x: x, row: 1, a: ax, b: bx)),
                "row 1 must be y[1] plus X's term, bit for bit")
            #expect(
                Tiny.same(Self.row(out, 3), Self.singleRow(y: y, x: x, row: 3, a: ay, b: by)),
                "row 3 must be y[3] plus Y's term, bit for bit")
            #expect(
                Tiny.maxAbsDiff(Self.row(out, 1), Self.row(y, 1)) > 1e-6,
                "X's term must be visible, or the check proves nothing")
        }

        @Test("N9_sharedAdapterOnPackedRowsKeepsBaseRowExact")
        func n9() throws {
            let (bank, unwrapped, wrapped) = try Self.fixture()
            try RowFixtures.makeX(bank)
            let x = Self.input(unwrapped, batch: 4, length: 5)
            let y = unwrapped(x)
            eval(y)
            let id = AdapterID("x")

            try bank.bindRows([id, id, nil, id])
            let out = wrapped(x)
            eval(out)
            bank.clearRows()

            try #require(out.shape == y.shape)
            #expect(Tiny.same(Self.row(out, 2), Self.row(y, 2)), "row 2 must be the base, bit for bit")
            let (a, b) = try Self.lowRank(bank, "x")
            for r in [0, 1, 3] {
                let expected = Self.singleRow(y: y, x: x, row: r, a: a, b: b)
                let diff = Tiny.maxAbsDiff(Self.row(out, r), expected)
                // Design 0004 amendment 3: rows sharing an adapter match the single-row formula bit
                // for bit, so a row's output does not depend on which rows share its batch (A4).
                #expect(diff == 0, "row \(r) differs from the single-row formula by \(diff)")
                #expect(
                    Tiny.maxAbsDiff(Self.row(out, r), Self.row(y, r)) > 1e-6,
                    "row \(r) must carry the adapter term")
            }
        }

        @Test("N10_allBaseRowsReturnTheBaseOutput")
        func n10() throws {
            let (bank, unwrapped, wrapped) = try Self.fixture()
            try RowFixtures.makeX(bank)
            let x = Self.input(unwrapped, batch: 2, length: 1)
            let y = unwrapped(x)
            eval(y)

            try bank.bindRows([nil, nil])
            let out = wrapped(x)
            eval(out)
            bank.clearRows()

            #expect(Tiny.same(out, y))
        }

        @Test("N11_noBindingIsBaseAndClearRowsRestoresIt")
        func n11() throws {
            let (bank, unwrapped, wrapped) = try Self.fixture()
            try RowFixtures.makeX(bank)
            let x = Self.input(unwrapped, batch: 2, length: 1)
            let y = unwrapped(x)
            eval(y)

            let unbound = wrapped(x)
            eval(unbound)
            #expect(Tiny.same(unbound, y), "no binding at all")

            let id = AdapterID("x")
            try bank.bindRows([id, id])
            let bound = wrapped(x)
            eval(bound)
            try #require(
                Tiny.maxAbsDiff(bound, y) > 1e-6, "a binding must change the output, or this proves nothing")

            bank.clearRows()
            let cleared = wrapped(x)
            eval(cleared)
            #expect(Tiny.same(cleared, y), "clearRows must restore the base output")
        }

        @Test("N12_rowCountMismatchFailsClosedAndRaisesFaultOnce")
        func n12() throws {
            let (bank, unwrapped, wrapped) = try Self.fixture()
            try RowFixtures.makeX(bank)
            try RowFixtures.makeY(bank)
            let x = Self.input(unwrapped, batch: 4, length: 1)
            let y = unwrapped(x)
            eval(y)

            try bank.bindRows([AdapterID("x"), nil, AdapterID("y")])
            let out = wrapped(x)
            eval(out)

            #expect(Tiny.same(out, y), "all 4 rows must be the base output")
            #expect(bank.takeRowFault(), "the mismatch must raise the fault")
            #expect(!bank.takeRowFault(), "the fault is reported once")
            bank.clearRows()
        }
    }
}
