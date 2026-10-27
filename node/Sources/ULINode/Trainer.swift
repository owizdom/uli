// Track I3. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers

/// Trains one adapter, one micro-step per call (design 0001, invariants 4 to 6).
public final class Trainer: @unchecked Sendable {
    private struct Sequence {
        var tokens: [Int]
        /// Index of the first completion token.
        var completionStart: Int
    }

    private let base: BaseModel
    private let bank: AdapterBank
    private let adapter: AdapterID
    private let config: TrainingConfig
    private let sequences: [Sequence]
    private let keys: [String]
    private let optimizer: AdamW

    private let lock = NSLock()
    private var stepsDone = 0
    private var updatesDone = 0
    private var order: [Int] = []
    private var orderEpoch = -1
    private var optimizerState: [String: AdamState] = [:]
    private var accumulated: [String: MLXArray] = [:]
    private var pending = 0

    public init(
        base: BaseModel, bank: AdapterBank, adapter: AdapterID,
        examples: [TrainingExample], config: TrainingConfig
    ) throws {
        let arrays = try bank.arrays(of: adapter)
        self.base = base
        self.bank = bank
        self.adapter = adapter
        self.config = config
        self.keys = arrays.keys.sorted()
        self.optimizer = AdamW(learningRate: config.learningRate, biasCorrection: true)
        self.sequences = examples.map { example in
            let prompt = base.tokenizer.encode(text: example.prompt)
            let completion = base.tokenizer.encode(text: example.completion)
            let all = Array((prompt + completion).prefix(max(config.maxTokens, 0)))
            return Sequence(tokens: all, completionStart: prompt.count)
        }
    }

    private var totalSteps: Int { sequences.count * max(config.epochs, 0) }

    public var isFinished: Bool { lock.withLock { stepsDone >= totalSteps } }
    public var microSteps: Int { lock.withLock { stepsDone } }
    public var optimizerUpdates: Int { lock.withLock { updatesDone } }

    /// Runs one micro-step and returns only after every array it produced is
    /// evaluated. Throws `ULIError.jobFinished` once the data is exhausted.
    /// Runs pieces of the current micro-step (design 0003) until it ends, and
    /// returns its report, or until `shouldYield()` is true between two pieces,
    /// and returns nil. Stub until track I5 implements it.
    public func advance(shouldYield: () -> Bool) throws -> MicroStepReport? {
        throw ULIError.unimplemented("Trainer.advance")
    }

    public func microStep() throws -> MicroStepReport {
        let start = DispatchTime.now().uptimeNanoseconds
        let index: Int = try lock.withLock {
            guard stepsDone < totalSteps else { throw ULIError.jobFinished }
            let epoch = stepsDone / sequences.count
            if orderEpoch != epoch {
                order = Self.shuffled(sequences.count, seed: config.seed, epoch: epoch)
                orderEpoch = epoch
            }
            return order[stepsDone % sequences.count]
        }
        let sequence = sequences[index]

        let model = base.model as Module
        model.train(true)
        defer { model.train(false) }

        let arrays = try bank.arrays(of: adapter)
        let names = keys
        let inputs = names.map { arrays[$0]! }

        var lossValue: Float = 0
        var grads: [String: MLXArray] = [:]
        let tokens = sequence.tokens
        if tokens.count >= 2 {
            let targets = MLXArray(Array(tokens.dropFirst()))
            let mask = MLXArray(
                (1 ..< tokens.count).map { $0 >= sequence.completionStart ? Float(1) : 0 })
            let count = max(mask.sum().item(Float.self), 1)
            let input = MLXArray(Array(tokens.dropLast()))[.newAxis]
            let lm = base.model
            let bank = self.bank, adapter = self.adapter

            let lossAndGrad = valueAndGrad(
                { (params: [MLXArray]) -> [MLXArray] in
                    let bound = Dictionary(uniqueKeysWithValues: zip(names, params))
                    let logits = bank.withBound(adapter, arrays: bound) {
                        lm(input, cache: nil)
                    }
                    let ce = crossEntropy(
                        logits: logits[0].asType(.float32), targets: targets, reduction: .none)
                    return [(ce * mask).sum() / count]
                },
                argumentNumbers: Array(0 ..< names.count))
            let (values, gradients) = lossAndGrad(inputs)
            eval(values + gradients)
            lossValue = values[0].item(Float.self)
            grads = Dictionary(uniqueKeysWithValues: zip(names, gradients))
        }

        var produced: [MLXArray] = []
        var updated = false
        try lock.withLock {
            if !grads.isEmpty {
                for (key, g) in grads {
                    accumulated[key] = accumulated[key].map { $0 + g } ?? g
                }
            }
            pending += 1
            stepsDone += 1
            let due = pending >= config.accumulation || stepsDone >= totalSteps
            if due && !accumulated.isEmpty {
                var next: [String: MLXArray] = [:]
                let divisor = Float(pending)
                for key in names {
                    let g = accumulated[key]! / divisor
                    let (p, s) = optimizer.applySingle(
                        gradient: g, parameter: arrays[key]!,
                        state: optimizerState[key] ?? optimizer.newState(parameter: arrays[key]!))
                    next[key] = p
                    optimizerState[key] = s
                    produced.append(contentsOf: s.innerState())
                }
                produced.append(contentsOf: Array(next.values))
                eval(produced)
                try bank.replace(adapter, arrays: next)
                accumulated = [:]
                pending = 0
                updatesDone += 1
                updated = true
            } else if due {
                pending = 0
                updatesDone += 1
                updated = true
            } else {
                produced.append(contentsOf: Array(accumulated.values))
                eval(produced)
            }
        }

        let end = DispatchTime.now().uptimeNanoseconds
        return MicroStepReport(
            loss: lossValue, tokens: tokens.count, optimizerUpdated: updated,
            durationNanos: max(end - start, 1), startNanos: start, endNanos: end)
    }

    // MARK: Deterministic shuffle

    private static func splitmix(_ state: inout UInt64) -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// Fisher-Yates from a seed derived from the config seed and the epoch.
    private static func shuffled(_ n: Int, seed: UInt64, epoch: Int) -> [Int] {
        var state = seed
        var derived = splitmix(&state) ^ (UInt64(epoch) &* 0xD6E8_FEB8_6659_FD93)
        var out = Array(0 ..< n)
        var i = n - 1
        while i > 0 {
            let j = Int(splitmix(&derived) % UInt64(i + 1))
            out.swapAt(i, j)
            i -= 1
        }
        return out
    }
}
