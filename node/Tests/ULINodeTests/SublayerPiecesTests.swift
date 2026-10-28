// Design 0003, amendments 13 to 15: sublayer pieces, per-piece timing, and the unchanged
// loss and gradients.

import Foundation
import MLX
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("SublayerPieces")
    struct SublayerPiecesTests {
        @Test("amendment13_pieceCountIsTwoLayersSublayersPlusThree")
        func pieceCount() throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try AdvanceTests.makeAdapter(bank, id, seed: 13)
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Tiny.examples(3),
                config: TrainingConfig(
                    maxTokens: 32, accumulation: 1, learningRate: 0.02, seed: 5, epochs: 1))
            let r = try #require(try trainer.advance(shouldYield: { false }))
            #expect(r.pieces == 2 * 4 * 2 + 3)
            #expect(r.pieces == 19)
        }

        @Test("amendment13_pieceInfoMapsFourLayersTwoSublayers")
        func pieceInfoMapping() {
            func info(_ i: Int) -> PieceInfo { Trainer.pieceInfo(of: i, layers: 4, sublayers: 2) }
            #expect(info(0) == PieceInfo(kind: "embed", layer: nil, part: nil))
            #expect(info(1) == PieceInfo(kind: "forward", layer: 0, part: 0))
            #expect(info(2) == PieceInfo(kind: "forward", layer: 0, part: 1))
            #expect(info(3) == PieceInfo(kind: "forward", layer: 1, part: 0))
            #expect(info(8) == PieceInfo(kind: "forward", layer: 3, part: 1))
            #expect(info(9) == PieceInfo(kind: "head", layer: nil, part: nil))
            #expect(info(10) == PieceInfo(kind: "backward", layer: 3, part: 1))
            #expect(info(11) == PieceInfo(kind: "backward", layer: 3, part: 0))
            #expect(info(12) == PieceInfo(kind: "backward", layer: 2, part: 1))
            #expect(info(17) == PieceInfo(kind: "backward", layer: 0, part: 0))
            #expect(info(18) == PieceInfo(kind: "update", layer: nil, part: nil))
        }

        @Test("amendment13_pieceInfoCoversEveryPieceOnce", arguments: [(4, 2), (32, 2), (3, 1), (5, 3)])
        func pieceInfoIsABijection(layers: Int, sublayers: Int) {
            let total = 2 * layers * sublayers + 3
            var forward = Set<[Int]>(), backward = Set<[Int]>()
            var kinds: [String] = []
            for i in 0 ..< total {
                let p = Trainer.pieceInfo(of: i, layers: layers, sublayers: sublayers)
                kinds.append(p.kind)
                switch p.kind {
                case "forward", "backward":
                    guard let l = p.layer, let q = p.part else {
                        Issue.record("piece \(i) has no layer or part"); continue
                    }
                    #expect(l >= 0 && l < layers && q >= 0 && q < sublayers)
                    if p.kind == "forward" { forward.insert([l, q]) } else { backward.insert([l, q]) }
                default:
                    #expect(p.layer == nil && p.part == nil, "piece \(i) (\(p.kind)) names a layer or part")
                }
            }
            #expect(forward.count == layers * sublayers)
            #expect(backward.count == layers * sublayers)
            #expect(kinds.first == "embed" && kinds.last == "update")
            #expect(kinds.filter { $0 == "head" }.count == 1)
            #expect(kinds[layers * sublayers + 1] == "head")
            // The 4L + 3 shape of Qwen3.5: 32 layers, 2 sublayers, 131 pieces.
            let qwenPieces: Int = 2 * 32 * 2 + 3
            #expect(qwenPieces == 131)
        }

        @Test("amendment14_pieceNanosHasOneEntryPerPiece")
        func pieceNanos() throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("t")
            try bank.create(id, config: AdapterConfig(), seed: 1)
            let examples = [TrainingExample(prompt: "abcdefghijklmnop", completion: "qrstuvwx")]
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: examples,
                config: TrainingConfig(maxTokens: 64, accumulation: 1))

            // Yield after every piece so the sum is compared with compute time, not duration.
            var report: MicroStepReport?
            while report == nil { report = try trainer.advance { true } }
            let r = try #require(report)
            #expect(r.pieceNanos.count == r.pieces)
            #expect(r.pieces == 19)
            #expect(r.pieceNanos.allSatisfy { $0 > 0 }, "a piece has zero time: \(r.pieceNanos)")
            let sum = r.pieceNanos.reduce(0, +)
            #expect(sum <= r.computeNanos + 1_000_000, "pieces \(sum) ns, compute \(r.computeNanos) ns")
            #expect(r.pieceNanos.max() == r.longestPieceNanos)
        }

        @Test("amendment14_pieceNanosOfAReportMadeByHandIsEmpty")
        func defaultPieceNanos() {
            let r = MicroStepReport(loss: 0, tokens: 0, optimizerUpdated: false, durationNanos: 1)
            #expect(r.pieceNanos.isEmpty)
        }

        @Test("amendment15_sublayerPiecesKeepLossAndGradients")
        func gradientsEqualWholeLayerReference() throws {
            // HeadPositionsTests.reference runs layerwiseLayer over the whole model with
            // valueAndGrad; the trainer now runs sublayer pieces.
            try HeadPositionsTests.check(
                TrainingExample(prompt: "The quick brown fox", completion: " jumps over the lazy dog"))
        }
    }
}

// Review finding F9-R1: every piece of every micro-step gets a label, including the single
// update piece of a sequence with no loss (design 0003, amendment 14).
@Suite struct PieceLabelsTests {
    @Test func aSinglePieceMicroStepIsOneUpdate() {
        #expect(Trainer.pieceInfos(pieces: 1, sublayers: 2) == [PieceInfo(kind: "update")])
    }

    @Test func aFullMicroStepMatchesPieceInfo() {
        let labels = Trainer.pieceInfos(pieces: 19, sublayers: 2)
        #expect(labels.count == 19)
        for (n, label) in labels.enumerated() {
            #expect(label == Trainer.pieceInfo(of: n, layers: 4, sublayers: 2))
        }
    }

    @Test func aQwenSizedMicroStepHas131Labels() {
        let labels = Trainer.pieceInfos(pieces: 131, sublayers: 2)
        #expect(labels.count == 131)
        #expect(labels.first == PieceInfo(kind: "embed"))
        #expect(labels[65] == PieceInfo(kind: "head"))
        #expect(labels.last == PieceInfo(kind: "update"))
    }
}
