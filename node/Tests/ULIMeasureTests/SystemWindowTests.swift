// Regression tests for review finding R1 on track F8: a window's swap-outs count from the last
// sample before the window, so swap-outs at the window's edges belong to it (design 0002,
// amendment 7, "the swap-outs during the arm").

import Foundation
import Testing

@testable import ULIMeasure

private func s(_ t: Double, swapouts: Int?, free: Int? = nil) -> Sample {
    Sample(
        tSeconds: t, mlxActive: 1, mlxPeak: 2, mlxCache: 3, residentBytes: 4,
        thermalState: "nominal", powerSource: "AC Power", sysFreeBytes: free, sysSwapouts: swapouts)
}

@Suite struct SystemWindowTests {
    @Test func swapoutsCountFromTheLastSampleBeforeTheWindow() {
        // 7 pages swap out between t = 9.5 (before the window) and t = 10.2 (its first sample).
        let samples = [s(9.0, swapouts: 100), s(9.5, swapouts: 100), s(10.2, swapouts: 107), s(10.7, swapouts: 110)]
        let w = SystemSummary.window(samples, from: 10.0, to: 11.0)
        #expect(w.swapouts == 10)
    }

    @Test func aWindowWithOneSampleCountsTheEdgeBeforeIt() {
        let samples = [s(9.6, swapouts: 50), s(10.1, swapouts: 54)]
        #expect(SystemSummary.window(samples, from: 10.0, to: 10.4).swapouts == 4)
    }

    @Test func theFirstWindowWithNoEarlierSampleCountsFromItsFirstSample() {
        let samples = [s(0.0, swapouts: 5), s(0.5, swapouts: 9)]
        #expect(SystemSummary.window(samples, from: 0.0, to: 1.0).swapouts == 4)
    }

    @Test func adjacentWindowsCoverEverySwapoutOnce() {
        let samples = (0..<20).map { s(Double($0) * 0.5, swapouts: $0 * $0) }
        let a = SystemSummary.window(samples, from: 0.0, to: 4.9)
        let b = SystemSummary.window(samples, from: 4.9, to: 9.5)
        #expect(a.swapouts! + b.swapouts! == 19 * 19)
    }

    @Test func otherStatisticsUseOnlySamplesInsideTheWindow() {
        let samples = [s(9.5, swapouts: 1, free: 1), s(10.0, swapouts: 2, free: 50), s(10.5, swapouts: 3, free: 70)]
        let w = SystemSummary.window(samples, from: 10.0, to: 11.0)
        #expect(w.freeMinBytes == 50)
        #expect(w.freeMaxBytes == 70)
    }

    @Test func noSampleInTheWindowGivesNilSwapouts() {
        let samples = [s(1.0, swapouts: 1)]
        #expect(SystemSummary.window(samples, from: 5.0, to: 6.0).swapouts == nil)
    }
}
