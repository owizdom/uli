// Design 0006 section 10.9.1, HS1 to HS10: EngineScheduler in hosted mode.

import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("HostedScheduler")
    struct HostedSchedulerTests {
        typealias H = HostedTiny

        @Test("HS1_idleCallsTrainOnePieceEachWithNoRequests")
        func hs1TrainsInTheGaps() async throws {
            let rig = try H.makeRig()
            do {
                let s = rig.scheduler
                s.attach(try H.makeTrainer(rig, adapter: "job"))
                let reached = await Tiny.waitUntil(timeout: 10) { s.stats.piecesRun >= 50 }
                await rig.close()
                try #require(reached, "50 pieces did not run within 10 s")
                let stats = s.stats
                let log = EngineSeam.log(s)
                #expect(log.count("pieceStart") == stats.piecesRun)
                #expect(stats.idleCalls >= stats.piecesRun)
                #expect(stats.idleCalls - stats.piecesRun <= 1, "idle calls that ran no work")
            } catch {
                await rig.close()
                throw error
            }
        }

        @Test("HS2_adapterAndBaseRowsShareAForwardAndMatchTheOwnedScheduler")
        func hs2MixedBatch() async throws {
            let reference = try await H.ownedReference()
            try await H.withRig { rig in
                let x = try H.storeX(rig)
                let s = rig.scheduler
                try await s.admitHosted(x)
                s.bindHosted(CBv2RequestID(1), adapter: x)
                s.bindHosted(CBv2RequestID(2), adapter: nil)
                let e1 = try rig.engine.submit(H.wire(1, prompt: 0))
                let e2 = try rig.engine.submit(H.wire(2, prompt: 1))
                async let t1 = H.tokens(e1)
                async let t2 = H.tokens(e2)
                let (got1, got2) = await (t1, t2)
                s.unbindHosted(CBv2RequestID(1))
                s.unbindHosted(CBv2RequestID(2))
                let log = EngineSeam.log(s)
                let shared = log.events.contains {
                    $0.kind == "forwardBegin" && $0.ids.contains(1) && $0.ids.contains(2)
                }
                #expect(shared, "no forward held both requests")
                #expect(got1.count == 8)
                #expect(got1 == reference.x0, "request 1 differs from the owned scheduler with X")
                #expect(got2 == reference.base1, "request 2 differs from the base tokens")
            }
        }

        @Test("HS3_aBoundRequestHoldsTrainingAndUnbindResumesIt")
        func hs3BoundRequestPausesTraining() async throws {
            try await H.withRig { rig in
                let s = rig.scheduler
                s.attach(try H.makeTrainer(rig, adapter: "job"))
                let warm = await Tiny.waitUntil(timeout: 10) { s.stats.piecesRun >= 2 }
                try #require(warm, "training never started")
                s.bindHosted(CBv2RequestID(7), adapter: nil)
                try await Task.sleep(nanoseconds: 100_000_000)  // a piece in flight ends
                let before = s.stats.piecesRun
                try await Task.sleep(nanoseconds: 300_000_000)
                #expect(s.stats.piecesRun == before, "a piece ran while a request was bound")
                #expect(s.queueDepth == 1)
                s.unbindHosted(CBv2RequestID(7))
                let resumed = await Tiny.waitUntil(timeout: 1) { s.stats.piecesRun > before }
                #expect(resumed, "pieces did not resume within 1 s")
                #expect(s.queueDepth == 0)
            }
        }

        @Test("HS4_admitRefusesUnknownInvalidTrainerAndFailedClosed")
        func hs4Refusals() async throws {
            try await H.withRig { rig in
                let s = rig.scheduler
                let x = try H.storeX(rig)
                let trainerID = AdapterID("t")
                let trainer = try H.makeTrainer(rig, adapter: "t")
                s.attach(trainer)
                await H.expectThrows(
                    "nope",
                    match: { if case .unknownAdapter = $0 { return true } else { return false } }
                ) { try await s.admitHosted(AdapterID("nope")) }
                await H.expectThrows(
                    "../x",
                    match: { if case .invalidAdapterID = $0 { return true } else { return false } }
                ) { try await s.admitHosted(AdapterID("../x")) }
                await H.expectThrows(
                    "trainer adapter", match: { $0 == .adapterNotServable(trainerID) }
                ) { try await s.admitHosted(trainerID) }
                EngineSeam.forceUntargeted(s, 1)
                await H.expectThrows("fail closed", match: { $0 == .adapterRowMismatch }) {
                    try await s.admitHosted(x)
                }
            }
        }

        @Test("HS5_aPinnedAdapterSurvivesOtherLoadsAndLoadsAtAnIdleCall")
        func hs5LoadAndPin() async throws {
            try await H.withRig(maxAdaptersPerBatch: 1, maxResident: 2) { rig in
                let s = rig.scheduler
                let y = try H.storeY(rig)
                let a = try H.storeAdapter(rig.bank, rig.store, "a", seed: 3, bSeed: 13)
                let b = try H.storeAdapter(rig.bank, rig.store, "b", seed: 4, bSeed: 14)
                try #require(!rig.store.residentIDs.contains(y))
                let loadsBefore = s.loadDurationsNanos.count
                try await s.admitHosted(y)
                #expect(s.loadDurationsNanos.count == loadsBefore + 1)
                try rig.store.acquire(a)
                rig.store.release(a)
                #expect(rig.store.residentIDs.contains(y))
                try rig.store.acquire(b)
                rig.store.release(b)
                #expect(rig.store.residentIDs.contains(y), "Y was evicted while admitted")
            }
        }

        @Test("HS6_anAdmitWaitsForRoomUnderTheBatchCap")
        func hs6WaitsForRoom() async throws {
            try await H.withRig { rig in
                let s = rig.scheduler
                var ids: [AdapterID] = []
                for (i, name) in ["a", "b", "c", "d", "e"].enumerated() {
                    ids.append(
                        try H.storeAdapter(
                            rig.bank, rig.store, name, seed: UInt64(i + 3), bSeed: UInt64(i + 13)))
                }
                for id in ids[0 ..< 4] { try await s.admitHosted(id) }
                let e = ids[4]
                let returned = Box(false)
                Task {
                    try? await s.admitHosted(e)
                    returned.value = true
                }
                try await Task.sleep(nanoseconds: 200_000_000)
                #expect(!returned.value, "the fifth admit returned with four admitted")
                s.releaseHosted(ids[0])
                let done = await Tiny.waitUntil(timeout: 1) { returned.value }
                #expect(done, "the waiting admit did not return within 1 s of a release")
            }
        }

        @Test("HS7_aBoundThenUnboundAdmissionIsReturned")
        func hs7UnbindReturnsAdmission() async throws {
            try await H.withRig(maxAdaptersPerBatch: 1, maxResident: 2) { rig in
                let s = rig.scheduler
                let x = try H.storeX(rig)
                let a = try H.storeAdapter(rig.bank, rig.store, "a", seed: 3, bSeed: 13)
                let b = try H.storeAdapter(rig.bank, rig.store, "b", seed: 4, bSeed: 14)
                for n in 1 ... 4 {
                    try await s.admitHosted(x)
                    s.bindHosted(CBv2RequestID(UInt64(n)), adapter: x)
                    s.unbindHosted(CBv2RequestID(UInt64(n)))
                }
                let admit = await H.finishes(within: 1) { try await s.admitHosted(a) }
                try #require(admit.done, "admitHosted(A) did not return: X's pin leaked")
                #expect(admit.error == nil)
                try rig.store.acquire(b)
                rig.store.release(b)
                let resident = rig.store.residentIDs
                #expect(resident.contains(a), "A was evicted")
                #expect(!resident.contains(x), "X was kept")
            }
        }

        @Test("HS8_rebindingToBaseReturnsTheAdmission")
        func hs8Rebind() async throws {
            try await H.withRig { rig in
                let s = rig.scheduler
                let x = try H.storeX(rig)
                var others: [AdapterID] = []
                for (i, name) in ["a", "b", "c", "d"].enumerated() {
                    others.append(
                        try H.storeAdapter(
                            rig.bank, rig.store, name, seed: UInt64(i + 3), bSeed: UInt64(i + 13)))
                }
                try await s.admitHosted(x)
                s.bindHosted(CBv2RequestID(5), adapter: x)
                s.bindHosted(CBv2RequestID(5), adapter: nil)
                #expect(s.queueDepth == 1)
                let queue = others
                let all = await H.finishes(within: 2) {
                    for id in queue { try await s.admitHosted(id) }
                }
                #expect(all.done, "an admit blocked: the rebind kept X's admission")
                #expect(all.error == nil)
            }
        }

        @Test("HS9_stopFailsWaitingAdmitsAndLeavesTheEngineServing")
        func hs9Stop() async throws {
            let rig = try H.makeRig()
            do {
                let s = rig.scheduler
                s.attach(try H.makeTrainer(rig, adapter: "job"))
                var ids: [AdapterID] = []
                for (i, name) in ["a", "b", "c", "d", "e"].enumerated() {
                    ids.append(
                        try H.storeAdapter(
                            rig.bank, rig.store, name, seed: UInt64(i + 3), bSeed: UInt64(i + 13)))
                }
                for id in ids[0 ..< 4] { try await s.admitHosted(id) }
                let outcome = Box<Error?>(nil)
                let finished = Box(false)
                let e = ids[4]
                Task {
                    do { try await s.admitHosted(e) } catch { outcome.value = error }
                    finished.value = true
                }
                try await Task.sleep(nanoseconds: 200_000_000)
                await s.stop()
                let ended = await Tiny.waitUntil(timeout: 2) { finished.value }
                try #require(ended, "the waiting admit never ended")
                #expect(outcome.value as? ULIError == .stopped)
                let piecesAtStop = s.stats.piecesRun
                let startsAtStop = EngineSeam.log(s).count("pieceStart")
                let tokens = await H.tokens(try rig.engine.submit(H.wire(1, prompt: 0)))
                #expect(tokens.count == 8, "the base request did not complete after stop")
                #expect(s.stats.piecesRun == piecesAtStop)
                #expect(EngineSeam.log(s).count("pieceStart") == startsAtStop)
                await rig.close()
            } catch {
                await rig.close()
                throw error
            }
        }

        @Test("HS10_hostedRefusesSubmitAndASecondAttachOwnedRefusesAttach")
        func hs10Modes() async throws {
            try await H.withRig { rig in
                let s = rig.scheduler
                #expect(s.isHosted)
                await H.expectThrows("submit", match: Self.isInvalidConfig) {
                    _ = try await s.submit(T.request(1, prompt: 0, maxTokens: 4)).value()
                }
                do {
                    try s.attachEngine(rig.engine)
                    Issue.record("second attachEngine did not throw")
                } catch let error as ULIError {
                    #expect(Self.isInvalidConfig(error), "second attach: \(error)")
                }
                let owned = try T.makeRig()
                defer { try? FileManager.default.removeItem(at: owned.directory) }
                #expect(!owned.scheduler.isHosted)
                do {
                    try owned.scheduler.attachEngine(rig.engine)
                    Issue.record("attachEngine on an owned scheduler did not throw")
                } catch let error as ULIError {
                    #expect(Self.isInvalidConfig(error), "owned attach: \(error)")
                }
            }
        }

        typealias T = EngineTiny

        static func isInvalidConfig(_ e: ULIError) -> Bool {
            if case .invalidConfig = e { return true } else { return false }
        }
    }
}
