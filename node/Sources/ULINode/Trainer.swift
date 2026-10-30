// Track I3. Seams: docs/design/0001-node-m0-seams.md.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers

/// What one piece of a micro-step is (design 0003, amendment 13).
public struct PieceInfo: Equatable, Sendable {
    public var kind: String
    public var layer: Int?
    public var part: Int?

    public init(kind: String, layer: Int? = nil, part: Int? = nil) {
        self.kind = kind
        self.layer = layer
        self.part = part
    }
}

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
    /// The adapter this trainer updates; serving refuses it while the job runs (design 0004 section 3.5).
    var adapterID: AdapterID { adapter }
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

    /// The micro-step after which the decay starts: the data of the epochs before the last
    /// `decayEpochs`. A `decayEpochs` above `epochs` starts the decay at 0, over the whole job;
    /// 0 puts the start at `totalSteps`, so the rate stays constant.
    private var decayStart: Int {
        let epochs = max(config.epochs, 0)
        let decayed = min(max(config.decayEpochs, 0), epochs)
        return sequences.count * (epochs - decayed)
    }

    /// The learning rate of the update applied by micro-step `step` (1-based, the micro-step
    /// whose end triggers the update). `base` while `step <= decayStart`, or when `decayStart`
    /// is not before `totalSteps`; after that it falls linearly: the first decayed step uses
    /// `base` and the last one `base / (totalSteps - decayStart)`, never 0.
    public static func learningRate(base: Float, step: Int, totalSteps: Int, decayStart: Int) -> Float {
        if step <= decayStart || decayStart >= totalSteps { return base }
        return base * Float(totalSteps - step + 1) / Float(totalSteps - decayStart)
    }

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
        let sublayers: Int
        /// Pieces done so far, and the index of the next one.
        var next = 0
        var longest: UInt64 = 0
        var longestKind = ""
        var pieceNanos: [UInt64] = []
        /// Time spent running pieces, excluding suspended time.
        var compute: UInt64 = 0
        /// `hidden[i * sublayers + p]` is the input of sublayer p of layer i;
        /// `hidden[layers * sublayers]` is the output of the last layer.
        var hidden: [MLXArray?]
        var cotangent: MLXArray?
        var grads: [String: MLXArray] = [:]
        var loss: Float = 0
        /// Rows the head piece ran on.
        var headRows = 0
        var total: Int
        var updated = false
        /// The learning rate of the update the last piece applied; nil when it applied none.
        var learningRate: Float?

        init(
            sequence: Sequence, arrays: [String: MLXArray], layers: Int, sublayers: Int,
            start: UInt64
        ) {
            self.sequence = sequence
            self.arrays = arrays
            self.layers = layers
            self.sublayers = sublayers
            self.start = start
            self.hidden = Array(repeating: nil, count: layers * sublayers + 1)
            // The last piece is the update. A sequence under 2 tokens has no loss: the update alone.
            self.total = sequence.tokens.count >= 2 ? 2 * layers * sublayers + 3 : 1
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
            throw ULIError.invalidConfig(
                "Trainer.advance: the base model does not conform to LayerwiseLanguageModel")
        }
        let step = try beginOrResume(
            layers: lm.layerwiseCount, sublayers: lm.layerwiseSublayerCount)
        do {
            while true {
                let began = DispatchTime.now().uptimeNanoseconds
                try runPiece(step, lm)
                let ended = DispatchTime.now().uptimeNanoseconds
                let elapsed = max(ended - began, 1)
                if elapsed > step.longest {
                    step.longest = elapsed
                    step.longestKind = Self.pieceInfo(
                        of: step.next, layers: step.layers, sublayers: step.sublayers,
                        total: step.total
                    ).kind
                }
                step.pieceNanos.append(elapsed)
                step.compute += elapsed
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
            preconditionFailure("Trainer.microStep: advance yielded without being asked to")
        }
        return report
    }

    private func beginOrResume(layers: Int, sublayers: Int) throws -> Step {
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
        var owned = 0
        for i in 0 ..< layers { for part in 0 ..< sublayers { owned += ownedKeys(layer: i, part: part).count } }
        precondition(owned == keys.count, "every adapter key must belong to exactly one sublayer")
        let step = Step(
            sequence: sequences[index], arrays: try bank.arrays(of: adapter), layers: layers,
            sublayers: sublayers, start: start)
        lock.withLock { current = step }
        return step
    }

    /// What piece `index` of a micro-step is. With L layers and S sublayers the micro-step has
    /// 2 * L * S + 3 pieces: embed, L * S forward, head, L * S backward in reverse order, update.
    /// `total` is the piece count of this micro-step; it differs from 2 * L * S + 3 only for the
    /// single-piece micro-step of a sequence with no loss, whose one piece is the update.
    public static func pieceInfo(
        of index: Int, layers: Int, sublayers: Int, total: Int? = nil
    ) -> PieceInfo {
        let n = layers * sublayers
        if index == (total ?? (2 * n + 3)) - 1 { return PieceInfo(kind: "update") }
        if index == 0 { return PieceInfo(kind: "embed") }
        if index <= n {
            let k = index - 1
            return PieceInfo(kind: "forward", layer: k / sublayers, part: k % sublayers)
        }
        if index == n + 1 { return PieceInfo(kind: "head") }
        let k = n - 1 - (index - n - 2)
        return PieceInfo(kind: "backward", layer: k / sublayers, part: k % sublayers)
    }

    /// The label of every piece of a micro-step with `pieces` pieces, for a model with
    /// `sublayers` sublayers per layer: one `update` for the single-piece micro-step of a sequence
    /// with no loss, otherwise `pieceInfo` over 2 * L * S + 3 pieces.
    public static func pieceInfos(pieces: Int, sublayers: Int) -> [PieceInfo] {
        let layers = pieces > 3 ? (pieces - 3) / (2 * sublayers) : 0
        return (0..<pieces).map { pieceInfo(of: $0, layers: layers, sublayers: sublayers, total: pieces) }
    }

    /// The adapter keys owned by sublayer `part` of layer `i`: part 0 owns the mixer
    /// (`linear_attn.` or `self_attn.`), part 1 owns `mlp.`.
    private func ownedKeys(layer i: Int, part: Int) -> [String] {
        let prefix = "layers.\(i)."
        return keys.filter { key in
            guard key.hasPrefix(prefix) else { return false }
            return key.dropFirst(prefix.count).hasPrefix("mlp.") == (part == 1)
        }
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
        let subs = step.sublayers
        let boundaries = layers * subs
        let model = base.model as Module
        let piece = step.next
        let bank = self.bank, adapter = self.adapter

        if piece == 0 {
            let input = MLXArray(Array(tokens.dropLast()))[.newAxis]
            let h = lm.layerwiseEmbed(input)
            eval(h)
            step.hidden[0] = h
        } else if piece <= boundaries {
            let k = piece - 1
            let i = k / subs, part = k % subs
            model.train(true)
            defer { model.train(false) }
            let h = bank.withBound(adapter, arrays: step.arrays) {
                lm.layerwiseSublayer(i, part, step.hidden[k]!)
            }
            eval(h)
            step.hidden[k + 1] = h
        } else if piece == boundaries + 1 {
            model.train(true)
            defer { model.train(false) }
            // Design 0003, amendment 11: only the positions whose next token is a completion
            // token reach the final norm, the output head and the loss. Position p predicts
            // token p + 1, so the rows are p in completionStart - 1 ..< count - 1.
            let first = max(step.sequence.completionStart - 1, 0)
            let rows = max(tokens.count - 1 - first, 0)
            step.headRows = rows
            let hiddenIn = step.hidden[boundaries]!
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
            step.hidden[boundaries] = nil
        } else {
            let k = boundaries - 1 - (piece - boundaries - 2)
            let i = k / subs, part = k % subs
            model.train(true)
            defer { model.train(false) }
            let names = ownedKeys(layer: i, part: part)
            let arrays = step.arrays
            let function: ([MLXArray]) -> [MLXArray] = { params in
                var bound = arrays
                for (name, value) in zip(names, params.dropFirst()) { bound[name] = value }
                return [bank.withBound(adapter, arrays: bound) { lm.layerwiseSublayer(i, part, params[0]) }]
            }
            let (_, vjps) = vjp(
                function, primals: [step.hidden[k]!] + names.map { arrays[$0]! },
                cotangents: [step.cotangent!])
            eval(vjps)
            for (name, g) in zip(names, vjps.dropFirst()) {
                step.grads[name] = step.grads[name].map { $0 + g } ?? g
            }
            step.cotangent = vjps[0]
            step.hidden[k] = nil
            if k == 0 { step.cotangent = nil }
        }
    }

    /// The last piece: accumulation, AdamW, `bank.replace`, counters.
    private func update(_ step: Step) throws {
        let arrays = step.arrays
        let names = keys
        let grads = step.grads
        var produced: [MLXArray] = []
        var updated = false
        var rate: Float?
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
            // `stepsDone` counts this micro-step, so it is the 1-based step of the schedule.
            let scheduled = Self.learningRate(
                base: config.learningRate, step: stepsDone, totalSteps: totalSteps,
                decayStart: decayStart)
            if due { rate = scheduled }
            if due && !accumulated.isEmpty {
                // AdamW reads `learningRate` when `applySingle` builds its graph, so it is set
                // before the calls below.
                optimizer.learningRate = scheduled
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
        step.learningRate = rate
    }

    private func makeReport(_ step: Step) -> MicroStepReport {
        let end = DispatchTime.now().uptimeNanoseconds
        let span = max(end - step.start, 1)
        return MicroStepReport(
            loss: step.loss, tokens: step.sequence.tokens.count, optimizerUpdated: step.updated,
            durationNanos: span, startNanos: step.start, endNanos: end,
            pieces: step.total, longestPieceNanos: min(step.longest, span),
            computeNanos: min(step.compute, span), longestPieceKind: step.longestKind,
            pieceNanos: step.pieceNanos, learningRate: step.learningRate)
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

// MARK: - Checkpoints (design 0005 section 5)

extension Trainer {
    /// True when no micro-step of the current update has run, so `pending` is 0.
    public var isAtUpdateBoundary: Bool { lock.withLock { pending == 0 } }

    /// Throws `ULIError.checkpoint("boundary")` between the micro-steps of one update.
    public func checkpoint(job: String) throws -> TrainerCheckpoint {
        let (steps, updates, held) = try lock.withLock {
            guard pending == 0 else {
                throw ULIError.checkpoint(
                    "boundary: \(pending) micro-steps of the current update have run")
            }
            return (stepsDone, updatesDone, optimizerState.mapValues { $0.innerState() })
        }
        let arrays = try bank.arrays(of: adapter)
        eval(Array(arrays.values) + held.values.flatMap { $0 })
        return TrainerCheckpoint(
            job: job, microSteps: steps, updates: updates, examples: sequences.count,
            config: config, adapter: arrays, moments: held)
    }

    /// Valid before the first micro-step only. Every check runs before anything changes.
    public func restore(_ checkpoint: TrainerCheckpoint) throws {
        try lock.withLock {
            guard stepsDone == 0, updatesDone == 0, pending == 0, current == nil,
                optimizerState.isEmpty
            else { throw ULIError.checkpoint("started: the trainer has already run a micro-step") }
        }
        guard checkpoint.examples == sequences.count else {
            throw ULIError.checkpoint(
                "examples: checkpoint has \(checkpoint.examples), trainer has \(sequences.count)")
        }
        guard checkpoint.config == config else {
            throw ULIError.checkpoint("config: the checkpoint's training config differs")
        }
        let existing = try bank.arrays(of: adapter)
        guard Set(checkpoint.adapter.keys) == Set(existing.keys),
            existing.allSatisfy({ checkpoint.adapter[$0.key]!.shape == $0.value.shape })
        else { throw ULIError.checkpoint("shape: adapter keys or shapes differ from the bank's") }
        for (key, state) in checkpoint.moments {
            guard let parameter = existing[key], state.count == 3,
                state[0].shape == parameter.shape, state[1].shape == parameter.shape,
                state[2].ndim == 0
            else { throw ULIError.checkpoint("shape: moments of \(key) do not fit the adapter") }
        }
        guard checkpoint.microSteps >= 0, checkpoint.microSteps <= totalSteps else {
            throw ULIError.checkpoint("counters: \(checkpoint.microSteps) micro-steps is out of range")
        }

        // Each state is built by AdamW's own `newState`, then its three arrays are overwritten,
        // so every later update still runs `applySingle` on a state mlx made.
        var restored: [String: AdamState] = [:]
        var written: [MLXArray] = []
        for (key, saved) in checkpoint.moments {
            let state = optimizer.newState(parameter: existing[key]!)
            let slots = state.innerState()
            guard slots.count == 3 else {
                throw ULIError.checkpoint("shape: the optimizer state of \(key) has \(slots.count) arrays")
            }
            for (slot, value) in zip(slots, saved) { slot._updateInternal(value) }
            written.append(contentsOf: slots)
            restored[key] = state
        }
        eval(Array(checkpoint.adapter.values) + written)
        try bank.replace(adapter, arrays: checkpoint.adapter)
        lock.withLock {
            optimizerState = restored
            stepsDone = checkpoint.microSteps
            updatesDone = checkpoint.updates
        }
    }
}
