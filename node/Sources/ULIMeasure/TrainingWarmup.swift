// The training warm-up A2 runs on EngineV2 before its first arm (design 0004 section 10.6).
// No model dependency: the bench passes each micro-step's plain values in.

import Foundation

/// What a throwaway trainer did before arm 0. The first training in a process pays one-time
/// costs (optimizer state, update kernels), so the arms start after one optimizer update has run.
public struct TrainingWarmup: Equatable, Sendable {
    /// One micro-step of the warm-up.
    public struct Step: Equatable, Sendable {
        public var optimizerUpdated: Bool
        public var longestPieceNanos: UInt64
        /// `embed`, `forward`, `head`, `backward` or `update`; empty when the micro-step names none.
        public var longestPieceKind: String
        /// Nanoseconds of the micro-step's `update` piece, which applies the optimizer update on
        /// every micro-step that completes an accumulation.
        public var updatePieceNanos: UInt64
        /// Seconds from attaching the trainer to the end of this micro-step.
        public var endSeconds: Double

        public init(
            optimizerUpdated: Bool, longestPieceNanos: UInt64, longestPieceKind: String, updatePieceNanos: UInt64,
            endSeconds: Double = 0
        ) {
            self.optimizerUpdated = optimizerUpdated
            self.longestPieceNanos = longestPieceNanos
            self.longestPieceKind = longestPieceKind
            self.updatePieceNanos = updatePieceNanos
            self.endSeconds = endSeconds
        }
    }

    /// The warm-up gives up when no optimizer update has completed after this many seconds.
    public static let timeoutSeconds: Double = 300

    public var microSteps: Int
    public var optimizerUpdates: Int
    /// Wall seconds from attaching the trainer to its detach completing.
    public var seconds: Double
    public var longestPieceSeconds: Double
    /// The kind label of the longest piece; `unnamed` when no micro-step names it.
    public var longestPieceKind: String
    public var updatePieceSeconds: Double
    /// Optimizer updates that ended within `timeoutSeconds` of attaching the trainer.
    public var updatesWithinLimit: Int

    /// The longest piece is the first micro-step's on a tie.
    public init(steps: [Step], seconds: Double) {
        microSteps = steps.count
        optimizerUpdates = steps.filter(\.optimizerUpdated).count
        self.seconds = seconds
        var longest: Step?
        for s in steps where s.longestPieceNanos > (longest?.longestPieceNanos ?? 0) { longest = s }
        longestPieceSeconds = Double(longest?.longestPieceNanos ?? 0) / 1e9
        longestPieceKind = longest.map { $0.longestPieceKind.isEmpty ? "unnamed" : $0.longestPieceKind } ?? "unnamed"
        updatePieceSeconds = Double(steps.map(\.updatePieceNanos).max() ?? 0) / 1e9
        updatesWithinLimit = steps.filter { $0.optimizerUpdated && $0.endSeconds <= Self.timeoutSeconds }.count
    }

    /// Non-nil when no optimizer update ended within `timeoutSeconds`: the arms would then pay the
    /// first update's cost, or the warm-up overran its limit.
    public var invalidReason: String? {
        guard updatesWithinLimit == 0 else { return nil }
        return "training warm-up: no optimizer update after \(Int(seconds.rounded())) s "
            + "(limit \(Int(Self.timeoutSeconds)) s), \(microSteps) micro-steps"
    }

    /// The `training_warmup` entry of `summary.json` results.
    public var json: JSONNode {
        .object([
            "micro_steps": .int(microSteps), "optimizer_updates": .int(optimizerUpdates),
            "seconds": .number(seconds), "longest_piece_seconds": .number(longestPieceSeconds),
            "longest_piece_kind": .string(longestPieceKind), "update_piece_seconds": .number(updatePieceSeconds),
        ])
    }
}
