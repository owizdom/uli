// MicroStepReport.computeNanos: the time spent running pieces, which excludes
// the time a micro-step spends suspended between `advance` calls.

import Foundation
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("ComputeTime") struct ComputeTimeTests {
        @Test func computeTimeExcludesSuspendedTimeAndCoversTheLongestPiece() throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("compute")
            try bank.create(id, config: AdapterConfig(), seed: 1)
            let examples = [TrainingExample(prompt: "abcdefghijklmnop", completion: "qrstuvwx")]
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: examples,
                config: TrainingConfig(maxTokens: 64, accumulation: 1))

            // Yield after every piece and sleep 20 ms while suspended.
            var report: MicroStepReport?
            var calls = 0
            while report == nil {
                report = try trainer.advance { true }
                calls += 1
                if report == nil { Thread.sleep(forTimeInterval: 0.02) }
            }
            let r = try #require(report)
            let suspended = UInt64(calls - 1) * 20_000_000
            #expect(calls > 1)
            #expect(r.computeNanos > 0)
            #expect(r.computeNanos >= r.longestPieceNanos)
            #expect(r.computeNanos <= r.durationNanos)
            // The sleeps fall between pieces, so they are in the span but not in compute.
            #expect(r.durationNanos - r.computeNanos >= suspended)
        }
    }
}
