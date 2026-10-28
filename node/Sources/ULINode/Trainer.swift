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

    /// The state of the micro-step in progress, kept between `advance` calls
    /// (design 0003). Only `advance` and `discardSuspended` touch it, from the
    /// one thread that owns the GPU.
    private final class Step {
        let sequence: Sequence
        /// The adapter arrays at the start of the micro-step; they do not change before its end.
        let arrays: [String: MLXArray]
        let start: UInt64
        let layers: Int
        /// Pieces done so far, and the index of the next one.
        var next = 0
        var longest: UInt64 = 0
        var longestKind = ""
        /// Time spent running pieces, excluding suspended time.
        var compute: UInt64 = 0
        /// `hidden[i]` is the input of layer i, `hidden[layers]` the output of the last layer.
        var hidden: [MLXArray?]
        var cotangent: MLXArray?
        var grads: [String: MLXArray] = [:]
        var loss: Float = 0
        /// Rows the head piece ran on.
        var headRows = 0
        var total: Int
        var updated = false

        init(sequence: Sequence, arrays: [String: MLXArray], layers: Int, start: UInt64) {
            self.sequence = sequence
            self.arrays = arrays
            self.layers = layers
            self.start = start
            self.hidden = Array(repeating: nil, count: layers + 1)
            // The last piece is the update. A sequence under 2 tokens has no loss: the update alone.
            self.total = sequence.tokens.count >= 2 ? 2 * layers + 3 : 1
        }
    }

    private var current: Step?
    private var lastGradients: [String: MLXArray] = [:]
    private var lastHeadRowCount = 0

    /// The raw adapter gradients of the last micro-step that ended: the sum over its backward
    /// pieces, before accumulation averaging and AdamW. Empty before the first micro-step and
    /// after one with no loss. Test-visible only (design 0003 tests, review R2-2).
    internal var lastStepGradients: [String: MLXArray] { lock.withLock { lastGradients } }

    /// How many rows the head piece ran on in the last micro-step that ended. Test-visible only
    /// (design 0003, amendment 11).
    internal var lastHeadRows: Int { lock.withLock { lastHeadRowCount } }

    /// Runs pieces of the current micro-step (design 0003) until it ends, and
    /// returns its report, or until `shouldYield()` is true between two pieces,
    /// and returns nil. At least one piece runs per call, and `shouldYield` is
    /// not asked after the last piece of a micro-step. A suspended micro-step
    /// changes neither the adapter nor the counters; the model is in eval mode
    /// between pieces. Throws `ULIError.jobFinished` once the data is exhausted.
    public func advance(shouldYield: () -> Bool) throws -> MicroStepReport? {
        guard let lm = base.model as? LayerwiseLanguageModel else {
            throw ULIError.unimplemented(
                "Trainer.advance: the base model does not conform to LayerwiseLanguageModel")
        }
        let step = try beginOrResume(layers: lm.layerwiseCount)
        do {
            while true {
                let began = DispatchTime.now().uptimeNanoseconds
                try runPiece(step, lm)
                let ended = DispatchTime.now().uptimeNanoseconds
                if max(ended - began, 1) > step.longest {
                    step.longest = max(ended - began, 1)
                    step.longestKind = Self.kind(of: step.next, layers: step.layers, total: step.total)
                }
                step.compute += max(ended - began, 1)
                step.next += 1
                if step.next >= step.total { break }
                if shouldYield() { return nil }
            }
            let report = makeReport(step)
            lock.withLock { current = nil }
            return report
        } catch {
            lock.withLock { current = nil }
            throw error
        }
    }

    /// Drops a suspended micro-step: no update, no counter change, no report.
    /// The same example is picked again by the next `advance`.
    public func discardSuspended() {
        lock.withLock { current = nil }
    }

    /// Whether a micro-step is suspended between pieces.
    public var isSuspended: Bool { lock.withLock { current != nil } }

    /// Runs one micro-step without yielding and returns its report. Throws
    /// `ULIError.jobFinished` once the data is exhausted.
    public func microStep() throws -> MicroStepReport {
        guard let report = try advance(shouldYield: { false }) else {
            throw ULIError.unimplemented("Trainer.microStep: advance yielded without being asked to")
        }
        return report
    }

    private func beginOrResume(layers: Int) throws -> Step {
        let start = DispatchTime.now().uptimeNanoseconds
        let existing: Step? = try lock.withLock {
            if let current { return current }
            guard stepsDone < totalSteps else { throw ULIError.jobFinished }
            return nil
        }
        if let existing { return existing }
        let index: Int = lock.withLock {
            let epoch = stepsDone / sequences.count
            if orderEpoch != epoch {
                order = Self.shuffled(sequences.count, seed: config.seed, epoch: epoch)
                orderEpoch = epoch
            }
            return order[stepsDone % sequences.count]
        }
        let step = Step(
            sequence: sequences[index], arrays: try bank.arrays(of: adapter), layers: layers,
            start: start)
        lock.withLock { current = step }
        return step
    }

    /// The kind of piece `index` of a micro-step with `total` pieces and `layers` layers.
    static func kind(of index: Int, layers: Int, total: Int) -> String {
        if index == total - 1 { return "update" }
        if index == 0 { return "embed" }
        if index <= layers { return "forward" }
        if index == layers + 1 { return "head" }
        return "backward"
    }

    /// One piece: embed, a forward layer, the head, a backward layer, or the update.
    /// Everything the piece produces is evaluated before it returns, and eval mode is restored.
    private func runPiece(_ step: Step, _ lm: LayerwiseLanguageModel) throws {
        if step.next == step.total - 1 {
            try update(step)
            return
        }
        let tokens = step.sequence.tokens
        let layers = step.layers
        let model = base.model as Module
        let piece = step.next
        let bank = self.bank, adapter = self.adapter

        if piece == 0 {
            let input = MLXArray(Array(tokens.dropLast()))[.newAxis]
            let h = lm.layerwiseEmbed(input)
            eval(h)
            step.hidden[0] = h
        } else if piece <= layers {
            let i = piece - 1
            model.train(true)
            defer { model.train(false) }
            let h = bank.withBound(adapter, arrays: step.arrays) {
                lm.layerwiseLayer(i, step.hidden[i]!)
            }
            eval(h)
            step.hidden[i + 1] = h
        } else if piece == layers + 1 {
            model.train(true)
            defer { model.train(false) }
            // Design 0003, amendment 11: only the positions whose next token is a completion
            // token reach the final norm, the output head and the loss. Position p predicts
            // token p + 1, so the rows are p in completionStart - 1 ..< count - 1.
            let first = max(step.sequence.completionStart - 1, 0)
            let rows = max(tokens.count - 1 - first, 0)
            step.headRows = rows
            let hiddenIn = step.hidden[layers]!
            if rows == 0 {
                // No completion token survived truncation: loss 0 and a zero cotangent.
                step.loss = 0
                step.cotangent = MLXArray.zeros(like: hiddenIn)
                eval(step.cotangent!)
            } else {
                let positions = MLXArray(Array(first ..< tokens.count - 1).map { Int32($0) })
                let targets = MLXArray(Array(tokens.dropFirst().suffix(rows)))
                let (values, gradients) = valueAndGrad(
                    { (p: [MLXArray]) -> [MLXArray] in
                        let selected = take(p[0], positions, axis: 1)
                        let logits = lm.layerwiseHead(selected)
                        let ce = crossEntropy(
                            logits: logits[0].asType(.float32), targets: targets, reduction: .mean)
                        return [ce]
                    },
                    argumentNumbers: [0])([hiddenIn])
                eval(values + gradients)
                step.loss = values[0].item(Float.self)
                step.cotangent = gradients[0]
            }
            step.hidden[layers] = nil
        } else {
            let i = layers - 1 - (piece - layers - 2)
            model.train(true)
            defer { model.train(false) }
            let prefix = "layers.\(i)."
            let names = keys.filter { $0.hasPrefix(prefix) }
            let arrays = step.arrays
            let function: ([MLXArray]) -> [MLXArray] = { params in
                var bound = arrays
                for (name, value) in zip(names, params.dropFirst()) { bound[name] = value }
                return [bank.withBound(adapter, arrays: bound) { lm.layerwiseLayer(i, params[0]) }]
            }
            let (_, vjps) = vjp(
                function, primals: [step.hidden[i]!] + names.map { arrays[$0]! },
                cotangents: [step.cotangent!])
            eval(vjps)
            for (name, g) in zip(names, vjps.dropFirst()) {
                step.grads[name] = step.grads[name].map { $0 + g } ?? g
            }
            step.cotangent = vjps[0]
            step.hidden[i] = nil
            if i == 0 { step.cotangent = nil }
        }
    }

    /// The last piece: accumulation, AdamW, `bank.replace`, counters.
    private func update(_ step: Step) throws {
        let arrays = step.arrays
        let names = keys
        let grads = step.grads
        var produced: [MLXArray] = []
        var updated = false
        try lock.withLock {
            lastGradients = grads
            lastHeadRowCount = step.headRows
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
        step.updated = updated
    }

    private func makeReport(_ step: Step) -> MicroStepReport {
        let end = DispatchTime.now().uptimeNanoseconds
        let span = max(end - step.start, 1)
        return MicroStepReport(
            loss: step.loss, tokens: step.sequence.tokens.count, optimizerUpdated: step.updated,
            durationNanos: span, startNanos: step.start, endNanos: end,
            pieces: step.total, longestPieceNanos: min(step.longest, span),
            computeNanos: min(step.compute, span), longestPieceKind: step.longestKind)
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
