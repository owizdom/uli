// Patch 0002: composing the per-layer entry points equals the full forward (design 0003).

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
import ULINode

extension NodeSuite {
    @Suite("Layerwise")
    struct LayerwiseTests {
        static func composed(_ model: LayerwiseLanguageModel, _ tokens: [Int]) -> MLXArray {
            var h = model.layerwiseEmbed(MLXArray(tokens)[.newAxis])
            for i in 0 ..< model.layerwiseCount { h = model.layerwiseLayer(i, h) }
            return model.layerwiseHead(h)
        }

        static func quantizedWrapper() throws -> Qwen35Model {
            MLXRandom.seed(7)
            let config = try JSONDecoder().decode(
                Qwen35Configuration.self, from: Data(Tiny.configJSON.utf8))
            let model = Qwen35Model(config)
            quantize(model: model, groupSize: 64, bits: 4)
            try model.prepare()
            model.train(false)
            eval(model)
            return model
        }

        @Test("patch0002_countEqualsDecoderLayers")
        func count() throws {
            let base = try Tiny.makeBase()
            let model = try #require(base.model as? LayerwiseLanguageModel)
            #expect(model.layerwiseCount == 4)
            let wrapper = try Self.quantizedWrapper()
            #expect(wrapper.layerwiseCount == 4)
        }

        @Test("patch0002_evalCompositionEqualsFullForwardBitwise", arguments: [7, 12, 16, 17, 40])
        func evalComposition(length: Int) throws {
            let base = try Tiny.makeBase()
            let model = try #require(base.model as? LayerwiseLanguageModel)
            let tokens = Tiny.prompt(length, count: length)
            let full = Tiny.logits(base, tokens)
            let pieces = Self.composed(model, tokens)
            eval(pieces)
            #expect(Tiny.same(full, pieces), "diff \(Tiny.maxAbsDiff(full, pieces))")
        }

        @Test("patch0002_wrapperForwardsToLanguageModel")
        func wrapper() throws {
            let wrapper = try Self.quantizedWrapper()
            for length in [9, 30] {
                let tokens = Tiny.prompt(length, count: length)
                let full = wrapper(MLXArray(tokens)[.newAxis], cache: nil)
                let pieces = Self.composed(wrapper, tokens)
                eval(full, pieces)
                #expect(Tiny.same(full, pieces), "diff \(Tiny.maxAbsDiff(full, pieces))")
            }
        }

        @Test("patch0002_trainingCompositionMatchesFullForward", arguments: [9, 33])
        func trainingComposition(length: Int) throws {
            let base = try Tiny.makeBase()
            let model = try #require(base.model as? LayerwiseLanguageModel)
            Tiny.module(base).train(true)
            defer { Tiny.module(base).train(false) }
            let tokens = Tiny.prompt(length, count: length)
            let full = Tiny.logits(base, tokens)
            let pieces = Self.composed(model, tokens)
            eval(pieces)
            #expect(Tiny.maxAbsDiff(full, pieces) < 1e-3, "diff \(Tiny.maxAbsDiff(full, pieces))")
        }

        /// Composes each layer from its sublayers; part 0 then part 1.
        static func composedBySublayers(_ model: LayerwiseLanguageModel, _ tokens: [Int]) -> MLXArray {
            var h = model.layerwiseEmbed(MLXArray(tokens)[.newAxis])
            for i in 0 ..< model.layerwiseCount {
                for part in 0 ..< model.layerwiseSublayerCount { h = model.layerwiseSublayer(i, part, h) }
            }
            return model.layerwiseHead(h)
        }

        @Test("amendment13_sublayerCountIsTwo")
        func sublayerCount() throws {
            let base = try Tiny.makeBase()
            let model = try #require(base.model as? LayerwiseLanguageModel)
            #expect(model.layerwiseSublayerCount == 2)
            let wrapper = try Self.quantizedWrapper()
            #expect(wrapper.layerwiseSublayerCount == 2)
        }

        @Test("amendment13_eachLayerEqualsItsSublayersComposed", arguments: [7, 16, 40])
        func eachLayerFromSublayers(length: Int) throws {
            // The tiny model has three gated-delta layers and one full-attention layer, so
            // every layer kind is covered by the loop.
            let base = try Tiny.makeBase()
            let model = try #require(base.model as? LayerwiseLanguageModel)
            let tokens = Tiny.prompt(length, count: length)
            var h = model.layerwiseEmbed(MLXArray(tokens)[.newAxis])
            eval(h)
            for i in 0 ..< model.layerwiseCount {
                let whole = model.layerwiseLayer(i, h)
                let part0 = model.layerwiseSublayer(i, 0, h)
                let part1 = model.layerwiseSublayer(i, 1, part0)
                eval(whole, part1)
                #expect(Tiny.same(whole, part1), "layer \(i): diff \(Tiny.maxAbsDiff(whole, part1))")
                #expect(!Tiny.same(h, part0), "layer \(i): part 0 left the hidden state unchanged")
                h = whole
            }
        }

        @Test("amendment13_sublayerCompositionEqualsFullForward", arguments: [9, 33])
        func sublayerCompositionFullForward(length: Int) throws {
            let base = try Tiny.makeBase()
            let model = try #require(base.model as? LayerwiseLanguageModel)
            let tokens = Tiny.prompt(length, count: length)
            let full = Tiny.logits(base, tokens)
            let pieces = Self.composedBySublayers(model, tokens)
            eval(pieces)
            #expect(Tiny.same(full, pieces), "diff \(Tiny.maxAbsDiff(full, pieces))")
        }

        @Test("amendment13_sublayerCompositionMatchesFullForwardInTraining", arguments: [9, 33])
        func sublayerTrainingComposition(length: Int) throws {
            let base = try Tiny.makeBase()
            let model = try #require(base.model as? LayerwiseLanguageModel)
            Tiny.module(base).train(true)
            defer { Tiny.module(base).train(false) }
            let tokens = Tiny.prompt(length, count: length)
            let full = Tiny.logits(base, tokens)
            let pieces = Self.composedBySublayers(model, tokens)
            eval(pieces)
            #expect(Tiny.maxAbsDiff(full, pieces) < 1e-3, "diff \(Tiny.maxAbsDiff(full, pieces))")
        }
    }
}
