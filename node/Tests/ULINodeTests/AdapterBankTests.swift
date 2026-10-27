// Design 0001 invariants 1 to 3 and unknown-adapter errors, against AdapterBank.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
import ULINode

extension NodeSuite {
    @Suite("AdapterBank")
    struct AdapterBankTests {
        static let fusedProjections = [
            "linear_attn.in_proj_qkv", "linear_attn.in_proj_z",
            "linear_attn.in_proj_b", "linear_attn.in_proj_a",
        ]

        @Test("invariant1_installReplacesEachTargetOnceAndSkipsFusedProjections")
        func installReplacesEachTargetOnce() throws {
            let base = try Tiny.makeBase()
            let targets = Tiny.targetModules(base)
            // 3 gated-delta layers: out_proj + 3 mlp; 1 attention layer: 4 attn + 3 mlp.
            try #require(targets.count == 3 * 4 + 1 * 7)
            let fused = Tiny.targetModules(base, targets: Self.fusedProjections)
            try #require(fused.count == 3 * 4)

            _ = try AdapterBank(base: base)

            for (path, before) in targets {
                let after = Tiny.targetModules(base)[path]
                #expect(after != nil, "\(path) disappeared")
                #expect(after.map { $0 !== before } ?? false, "\(path) was not replaced")
                #expect(
                    after.map { type(of: $0) != QuantizedLinear.self && type(of: $0) != Linear.self } ?? false,
                    "\(path) is still the bare base layer")
            }
            for (path, before) in fused {
                #expect(
                    Tiny.targetModules(base, targets: Self.fusedProjections)[path] === before,
                    "\(path) must keep the fused serving path")
            }
        }

        @Test("invariant1_installAllocatesNoCopyOfBaseArrays")
        func installAllocatesNoCopyOfBaseArrays() throws {
            let base = try Tiny.makeBase()
            let model = Tiny.module(base)
            let baseBytes = Tiny.nbytes(model.parameters().flattened().map { $0.1 })
            Memory.clearCache()
            let before = Memory.activeMemory

            let bank = try AdapterBank(base: base)
            let id = AdapterID("one")
            try bank.create(id, config: AdapterConfig(rank: 4), seed: 1)
            let adapter = try bank.parameters(of: id)
            eval(Array(adapter.values))
            Memory.clearCache()
            let added = Memory.activeMemory - before

            let adapterBytes = Tiny.nbytes(adapter.values)
            try #require(adapterBytes > 0)
            // A copy of the base would add baseBytes; allow a quarter of it as slack.
            #expect(
                added <= adapterBytes + baseBytes / 4,
                "installing added \(added) B, adapter is \(adapterBytes) B, base is \(baseBytes) B")
        }

        @Test("invariant2_noActiveAdapterReturnsBaseOutputExactly")
        func noActiveAdapterReturnsBaseOutput() throws {
            let base = try Tiny.makeBase()
            let tokens = Tiny.prompt(3, count: 16)
            let reference = Tiny.logits(base, tokens)

            let bank = try AdapterBank(base: base)
            #expect(bank.active == nil)
            #expect(Tiny.same(Tiny.logits(base, tokens), reference), "installed, nothing created")

            try bank.create(AdapterID("a"), config: AdapterConfig(rank: 4), seed: 1)
            #expect(bank.active == nil, "create must not activate")
            #expect(Tiny.same(Tiny.logits(base, tokens), reference), "adapter exists, inactive")

            try bank.setActive(nil)
            #expect(Tiny.same(Tiny.logits(base, tokens), reference), "explicit nil")
        }

        @Test("invariant3_setActiveAffectsOnlyTheNextForward")
        func setActiveAffectsOnlyTheNextForward() throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("a")
            try bank.create(id, config: AdapterConfig(rank: 4), seed: 1)
            // The only way to a non-trivial adapter through the contract is to train one.
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Tiny.examples(8),
                config: TrainingConfig(maxTokens: 16, accumulation: 1, learningRate: 0.05, epochs: 1))
            for _ in 0 ..< 3 { _ = try trainer.microStep() }

            let tokens = Tiny.prompt(4, count: 16)
            try bank.setActive(nil)
            let plain = Tiny.logits(base, tokens)
            try bank.setActive(id)
            #expect(bank.active == id)
            let adapted = Tiny.logits(base, tokens)
            try #require(
                Tiny.maxAbsDiff(plain, adapted) > 1e-6, "a trained adapter must change the output")

            // Graph built while inactive, adapter activated before evaluation:
            // the forward already happened, so the output is the base output.
            try bank.setActive(nil)
            let builtInactive = Tiny.lazyLogits(base, tokens)
            try bank.setActive(id)
            eval(builtInactive)
            #expect(Tiny.same(builtInactive, plain), "setActive leaked into an earlier forward")

            // And the other way round.
            let builtActive = Tiny.lazyLogits(base, tokens)
            try bank.setActive(nil)
            eval(builtActive)
            #expect(Tiny.same(builtActive, adapted), "setActive leaked into an earlier forward")

            // The next forward sees the new setting.
            #expect(Tiny.same(Tiny.logits(base, tokens), plain))
        }

        @Test("unknownAdapter_setActiveThrows")
        func setActiveUnknown() throws {
            let bank = try AdapterBank(base: try Tiny.makeBase())
            let id = AdapterID("missing")
            #expect(throws: ULIError.unknownAdapter(id)) { try bank.setActive(id) }
            #expect(bank.active == nil)
        }

        @Test("unknownAdapter_parametersOfThrows")
        func parametersUnknown() throws {
            let bank = try AdapterBank(base: try Tiny.makeBase())
            let id = AdapterID("missing")
            #expect(throws: ULIError.unknownAdapter(id)) { _ = try bank.parameters(of: id) }
        }

        @Test("unknownAdapter_removeThrows")
        func removeUnknown() throws {
            let bank = try AdapterBank(base: try Tiny.makeBase())
            let id = AdapterID("missing")
            #expect(throws: ULIError.unknownAdapter(id)) { try bank.remove(id) }
        }

        @Test("unknownAdapter_trainerInitThrows")
        func trainerUnknown() throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("missing")
            #expect(throws: ULIError.unknownAdapter(id)) {
                _ = try Trainer(
                    base: base, bank: bank, adapter: id, examples: Tiny.examples(2),
                    config: TrainingConfig())
            }
        }

        @Test("bank_createListsAndRemoveDeactivates")
        func createListsAndRemoveDeactivates() throws {
            let bank = try AdapterBank(base: try Tiny.makeBase())
            let a = AdapterID("a"), b = AdapterID("b")
            try bank.create(a, config: AdapterConfig(rank: 4), seed: 1)
            try bank.create(b, config: AdapterConfig(rank: 4), seed: 2)
            #expect(Set(bank.adapterIDs) == [a, b])
            try bank.setActive(a)
            try bank.remove(a)
            #expect(Set(bank.adapterIDs) == [b])
            #expect(bank.active == nil, "removing the active adapter leaves none active")
            #expect(throws: ULIError.unknownAdapter(a)) { try bank.setActive(a) }
        }
    }
}
