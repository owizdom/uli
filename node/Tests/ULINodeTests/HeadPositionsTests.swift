// Design 0003, amendment 11: the head piece runs on completion positions only, and the loss and
// every raw adapter gradient equal those of the head over all positions.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("HeadPositions")
    struct HeadPositionsTests {
        /// Loss and raw gradients with the head over every position, built from the public
        /// layerwise API; the completion mask is the only thing that selects positions.
        static func reference(
            base: BaseModel, bank: AdapterBank, id: AdapterID, example: TrainingExample, maxTokens: Int
        ) throws -> (loss: Float, grads: [String: MLXArray], completionRows: Int) {
            let lm = try #require(base.model as? LayerwiseLanguageModel)
            let prompt = base.tokenizer.encode(text: example.prompt)
            let completion = base.tokenizer.encode(text: example.completion)
            let tokens = Array((prompt + completion).prefix(maxTokens))
            let targets = MLXArray(Array(tokens.dropFirst()))
            let mask = MLXArray((1 ..< tokens.count).map { $0 >= prompt.count ? Float(1) : 0 })
            let rows = (1 ..< tokens.count).filter { $0 >= prompt.count }.count
            let count = max(mask.sum().item(Float.self), 1)
            let input = MLXArray(Array(tokens.dropLast()))[.newAxis]
            let arrays = try bank.arrays(of: id)
            let names = arrays.keys.sorted()
            Tiny.module(base).train(true)
            defer { Tiny.module(base).train(false) }
            let (values, gradients) = valueAndGrad(
                { (params: [MLXArray]) -> [MLXArray] in
                    let bound = Dictionary(uniqueKeysWithValues: zip(names, params))
                    var h = lm.layerwiseEmbed(input)
                    h = bank.withBound(id, arrays: bound) {
                        var x = h
                        for i in 0 ..< lm.layerwiseCount { x = lm.layerwiseLayer(i, x) }
                        return x
                    }
                    let logits = lm.layerwiseHead(h)
                    let ce = crossEntropy(
                        logits: logits[0].asType(.float32), targets: targets, reduction: .none)
                    return [(ce * mask).sum() / count]
                },
                argumentNumbers: Array(0 ..< names.count))(names.map { arrays[$0]! })
            eval(values + gradients)
            return (
                values[0].item(Float.self), Dictionary(uniqueKeysWithValues: zip(names, gradients)),
                rows
            )
        }

        /// One micro-step of the trainer; returns its loss, raw gradients and head rows.
        static func trained(
            base: BaseModel, bank: AdapterBank, id: AdapterID, example: TrainingExample, maxTokens: Int
        ) throws -> (loss: Float, grads: [String: MLXArray], headRows: Int) {
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: [example],
                config: TrainingConfig(
                    maxTokens: maxTokens, accumulation: 1, learningRate: 1e-3, seed: 0, epochs: 1))
            let report = try #require(try trainer.advance(shouldYield: { false }))
            return (report.loss, trainer.lastStepGradients, trainer.lastHeadRows)
        }

        static func check(_ example: TrainingExample, maxTokens: Int = 64, expectNonzero: Bool = true) throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try AdvanceTests.makeAdapter(bank, id, seed: 21)
            let want = try reference(base: base, bank: bank, id: id, example: example, maxTokens: maxTokens)
            let got = try trained(base: base, bank: bank, id: id, example: example, maxTokens: maxTokens)

            #expect(got.headRows == want.completionRows, "head ran on \(got.headRows) rows, completion has \(want.completionRows)")
            #expect(abs(got.loss - want.loss) <= 1e-5 * max(1, abs(want.loss)), "loss \(got.loss) vs \(want.loss)")
            #expect(Set(got.grads.keys) == Set(want.grads.keys))
            var nonzero = 0
            for (name, w) in want.grads {
                let g = try #require(got.grads[name], "no gradient for \(name)")
                let scale = abs(w.asType(.float32)).max().item(Float.self)
                if scale > 0 { nonzero += 1 }
                // Same tolerance as the raw-gradient test in AdvanceTests.
                #expect(
                    allClose(g.asType(.float32), w.asType(.float32), rtol: 1e-3, atol: Double(1e-3 * scale + 1e-8))
                        .item(Bool.self),
                    "\(name): max difference \(Tiny.maxAbsDiff(g, w)), scale \(scale)")
            }
            if expectNonzero {
                #expect(nonzero == want.grads.count, "only \(nonzero) of \(want.grads.count) gradients non-zero")
            } else {
                #expect(nonzero == 0, "\(nonzero) gradients are non-zero")
            }
        }

        @Test("amendment11_headOnCompletionPositionsEqualsFullHead")
        func completionPositions() throws {
            try Self.check(TrainingExample(prompt: "the quick brown fox", completion: " jumps over"))
        }

        @Test("amendment11_oneTokenCompletion")
        func oneTokenCompletion() throws {
            try Self.check(TrainingExample(prompt: "the quick brown fox", completion: "x"))
        }

        @Test("amendment11_fullyTruncatedCompletionHasZeroLossAndGradient")
        func truncatedCompletion() throws {
            // 19 prompt bytes, cut at 5 tokens: no completion token survives.
            let example = TrainingExample(prompt: "the quick brown fox", completion: " jumps over")
            try Self.check(example, maxTokens: 5, expectNonzero: false)
            // Cut exactly at the prompt end: still no completion token.
            try Self.check(example, maxTokens: 19, expectNonzero: false)
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try AdvanceTests.makeAdapter(bank, id, seed: 21)
            let got = try Self.trained(base: base, bank: bank, id: id, example: example, maxTokens: 5)
            #expect(got.loss == 0 && got.headRows == 0)
        }
    }
}
