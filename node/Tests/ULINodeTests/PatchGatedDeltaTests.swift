// Patch 0001: the Qwen3.5 text forward takes the differentiable gated-delta
// path in training mode (patches/mlx-swift-lm/0001-*.patch).

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

extension NodeSuite {
    @Suite("Patch 0001")
    struct GatedDeltaTraining {
        @Test("patch0001_backwardThroughQwen35GatedDeltaIsFinite")
        func backwardIsFinite() throws {
            let base = try Tiny.makeBase()
            let model = base.model as! Qwen35TextModel
            model.train(true)

            let trainable = model.trainableParameters().flattened()
            try #require(!trainable.isEmpty)
            #expect(trainable.contains { $0.0.contains("linear_attn") })

            let x = MLXArray(Tiny.prompt(0))[.newAxis]
            let y = MLXArray(Tiny.prompt(1))[.newAxis]
            let vg = valueAndGrad(model: model) { (m: Qwen35TextModel, x: MLXArray, y: MLXArray) in
                crossEntropy(logits: m(x, cache: nil), targets: y, reduction: .mean)
            }
            let (loss, grads) = vg(model, x, y)
            let flat = grads.flattened()
            eval(loss)
            eval(flat.map { $0.1 })

            #expect(Tiny.isFinite(loss))
            #expect(flat.count == trainable.count)
            for (key, g) in flat { #expect(Tiny.isFinite(g), "non-finite gradient for \(key)") }
            // A gated-delta parameter only gets a gradient through the recurrence.
            let gdn = flat.filter { $0.0.contains("linear_attn") }
            #expect(gdn.contains { abs($0.1).max().item(Float.self) > 0 })
        }
    }
}
