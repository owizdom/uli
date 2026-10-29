// Tests for the training warm-up record of A2 on EngineV2 (design 0004 section 10.6): the
// summary fields and the rule that a warm-up with no optimizer update invalidates the run.
// No model, no network.

import Foundation
import Testing

@testable import ULIMeasure

private let ms: UInt64 = 1_000_000

private func step(
    updated: Bool = false, longest: UInt64 = 10 * ms, kind: String = "forward", update: UInt64 = 1 * ms
) -> TrainingWarmup.Step {
    TrainingWarmup.Step(
        optimizerUpdated: updated, longestPieceNanos: longest, longestPieceKind: kind, updatePieceNanos: update)
}

@Suite struct TrainingWarmupTests {
    @Test func countsMicroStepsAndOptimizerUpdates() {
        let w = TrainingWarmup(
            steps: [step(), step(), step(), step(updated: true), step(), step(updated: true)], seconds: 12.5)
        #expect(w.microSteps == 6)
        #expect(w.optimizerUpdates == 2)
        #expect(w.seconds == 12.5)
    }

    @Test func longestPieceCarriesItsKind() {
        let w = TrainingWarmup(
            steps: [
                step(longest: 40 * ms, kind: "forward"), step(longest: 296 * ms, kind: "head"),
                step(longest: 90 * ms, kind: "backward"),
            ], seconds: 1)
        #expect(w.longestPieceSeconds == 0.296)
        #expect(w.longestPieceKind == "head")
    }

    @Test func aTieForTheLongestPieceKeepsTheEarlierMicroStep() {
        let w = TrainingWarmup(
            steps: [step(longest: 50 * ms, kind: "forward"), step(longest: 50 * ms, kind: "backward")], seconds: 1)
        #expect(w.longestPieceKind == "forward")
    }

    @Test func aKindTheStepDoesNotNameIsUnnamed() {
        let w = TrainingWarmup(steps: [step(longest: 5 * ms, kind: "")], seconds: 1)
        #expect(w.longestPieceKind == "unnamed")
    }

    @Test func updatePieceIsTheLongestUpdatePieceOverAllMicroSteps() {
        let w = TrainingWarmup(
            steps: [
                step(update: 2 * ms), step(update: 8 * ms), step(updated: true, update: 619 * ms),
                step(update: 3 * ms),
            ], seconds: 1)
        #expect(w.updatePieceSeconds == 0.619)
    }

    @Test func noMicroStepsRecordsZerosAndAnUnnamedKind() {
        let w = TrainingWarmup(steps: [], seconds: 300)
        #expect(w.microSteps == 0)
        #expect(w.optimizerUpdates == 0)
        #expect(w.longestPieceSeconds == 0)
        #expect(w.longestPieceKind == "unnamed")
        #expect(w.updatePieceSeconds == 0)
    }

    @Test func jsonNamesTheSixFieldsOfTheSummary() {
        let w = TrainingWarmup(
            steps: [step(updated: true, longest: 619 * ms, kind: "update", update: 619 * ms), step()], seconds: 31.25)
        guard case .object(let o) = w.json else { Issue.record("not an object"); return }
        #expect(
            Set(o.keys)
                == [
                    "micro_steps", "optimizer_updates", "seconds", "longest_piece_seconds", "longest_piece_kind",
                    "update_piece_seconds",
                ])
        #expect(o["micro_steps"] == .int(2))
        #expect(o["optimizer_updates"] == .int(1))
        #expect(o["seconds"] == .number(31.25))
        #expect(o["longest_piece_seconds"] == .number(0.619))
        #expect(o["longest_piece_kind"] == .string("update"))
        #expect(o["update_piece_seconds"] == .number(0.619))
    }

    @Test func jsonEncodesIntoTheSummary() throws {
        let w = TrainingWarmup(steps: [step(updated: true)], seconds: 2)
        let data = try EvidenceBundle.encoder(pretty: false).encode(w.json)
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains("\"micro_steps\":1"))
        #expect(text.contains("\"longest_piece_kind\":\"forward\""))
    }

    @Test func oneOptimizerUpdateIsEnough() {
        #expect(TrainingWarmup(steps: [step(updated: true)], seconds: 4).invalidReason == nil)
    }

    @Test func noOptimizerUpdateInvalidatesTheRunAndNamesTheWarmup() {
        let reason = TrainingWarmup(steps: [step(), step(), step()], seconds: 300).invalidReason
        #expect(reason?.contains("training warm-up") == true)
        #expect(reason?.contains("300") == true)
    }

    @Test func aWarmupWithNoMicroStepAtAllIsInvalidToo() {
        #expect(TrainingWarmup(steps: [], seconds: 300).invalidReason?.contains("training warm-up") == true)
    }

    @Test func theLimitIsFiveMinutes() {
        #expect(TrainingWarmup.timeoutSeconds == 300)
    }
}
