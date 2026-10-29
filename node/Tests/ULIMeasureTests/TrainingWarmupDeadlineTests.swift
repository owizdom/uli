// The training warm-up's deadline (design 0004 section 10.6): "A warm-up that reaches no update
// within 300 s makes the run invalid." An update that ends after the limit does not count.

import Foundation
import Testing

@testable import ULIMeasure

private func step(updated: Bool, endSeconds: Double) -> TrainingWarmup.Step {
    TrainingWarmup.Step(
        optimizerUpdated: updated, longestPieceNanos: 1_000_000, longestPieceKind: "forward",
        updatePieceNanos: 1_000_000, endSeconds: endSeconds)
}

@Suite struct TrainingWarmupDeadlineTests {
    @Test func anUpdateEndingAfterTheLimitLeavesTheRunInvalid() {
        let w = TrainingWarmup(
            steps: [step(updated: false, endSeconds: 120), step(updated: true, endSeconds: 300.05)], seconds: 300.1)
        #expect(w.invalidReason != nil)
    }

    @Test func anUpdateEndingWithinTheLimitKeepsTheRunValid() {
        let w = TrainingWarmup(
            steps: [step(updated: false, endSeconds: 120), step(updated: true, endSeconds: 299.9)], seconds: 300.1)
        #expect(w.invalidReason == nil)
    }
}
