// Design 0005 section 10.5, NC7 to NC9: EngineScheduler.runOnIdle, jobEnd and queueDepth.

import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("RunOnIdle")
    struct RunOnIdleTests {
        typealias T = EngineTiny

        @Test("NC7_runOnIdleRunsOnThePieceThreadBetweenPiecesAndAfterOutstandingRequests")
        func nc7RunOnIdleRunsOnTheTrainingThread() async throws {
            try await T.withRig { rig in
                let s = rig.scheduler
                let pieceThreads = Box<[ObjectIdentifier]>([])
                EngineSeam.setPieceHook(s) { _ in
                    let id = ObjectIdentifier(Thread.current)
                    pieceThreads.update { if !$0.contains(id) { $0.append(id) } }
                }
                s.attach(try T.makeTrainer(rig, adapter: "job"))
                let warm = await Tiny.waitUntil { s.stats.piecesRun >= 3 }
                try #require(warm, "training never started")

                let (thread, logLength) = try await s.runOnIdle {
                    (ObjectIdentifier(Thread.current), s.eventLog.count)
                }
                let threads = pieceThreads.value
                #expect(threads.count == 1, "the piece hook saw \(threads.count) threads")
                #expect(threads.contains(thread), "the closure ran off the piece thread")
                let log = EngineSeam.log(s)
                try #require(logLength >= 1 && logLength < log.events.count)
                #expect(log.events[logLength - 1].kind == "pieceEnd", "not right after a pieceEnd")
                let next = log.events[logLength...].first { $0.kind == "pieceStart" || $0.kind == "pieceEnd" }
                #expect(next?.kind == "pieceStart", "the next piece event is not a pieceStart")

                let handle = s.submit(T.request(77, prompt: 1, maxTokens: 16))
                let finished = try await s.runOnIdle { () -> Bool in
                    s.eventLog.contains { $0.kind == "finish" && $0.ids == [77] }
                }
                #expect(finished, "the closure started before the request finished")
                _ = try await handle.value()

                let value = try await s.runOnIdle { 41 + 1 }
                #expect(value == 42)

                struct Boom: Error {}
                var thrown = false
                do { try await s.runOnIdle { throw Boom() } } catch is Boom { thrown = true }
                #expect(thrown, "the closure's error was not rethrown")
            }
        }

        @Test("NC8_jobEndReportsFinishedAndFailedWithTheAdapterName")
        func nc8JobEndOutcomes() async throws {
            try await T.withRig { rig in
                let s = rig.scheduler
                let finishing = try T.makeTrainer(rig, adapter: "done", epochs: 1)
                s.attach(finishing)
                #expect(s.jobEnd(of: finishing) == nil)
                let done = await Tiny.waitUntil { s.jobEnd(of: finishing) != nil }
                try #require(done, "the job never ended")
                #expect(s.jobEnd(of: finishing) == .finished)

                let failing = try T.makeTrainer(rig, adapter: "gone")
                s.attach(failing)
                let started = await Tiny.waitUntil { s.stats.piecesRun >= 2 }
                try #require(started, "training never started")
                try rig.bank.remove(AdapterID("gone"))
                let ended = await Tiny.waitUntil { s.jobEnd(of: failing) != nil }
                try #require(ended, "the failing job never ended")
                guard case .failed(let message) = s.jobEnd(of: failing) else {
                    Issue.record("expected .failed, got \(String(describing: s.jobEnd(of: failing)))")
                    return
                }
                #expect(message.contains("gone"), "message does not name the adapter: \(message)")
            }
        }

        @Test("NC9_queueDepthCountsOutstandingRequestsAndDropsToZero")
        func nc9QueueDepth() async throws {
            try await T.withRig { rig in
                let s = rig.scheduler
                let held = Box(false)
                let release = Box(false)
                EngineSeam.setPieceHook(s) { _ in
                    guard !held.value else { return }
                    held.value = true
                    Thread.sleep(forTimeInterval: 0.2)
                    release.value = true
                }
                s.attach(try T.makeTrainer(rig, adapter: "job"))
                let holding = await Tiny.waitUntil { held.value && !release.value }
                try #require(holding, "the piece hook never held a piece")
                let handles = (0 ..< 3).map {
                    s.submit(T.request(UInt64(200 + $0), prompt: $0, maxTokens: 4))
                }
                #expect(s.queueDepth == 3, "queueDepth during the hold was \(s.queueDepth)")
                for handle in handles { _ = try await handle.value() }
                #expect(s.queueDepth == 0)
            }
        }
    }
}
