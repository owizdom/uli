// Design 0004 section 11.3, N19 to N30 and N32: the EngineV2 driver (track T7).
// N31 (the training gate) is in TrainingGateTests.swift.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("EngineScheduler")
    struct EngineSchedulerTests {
        typealias T = EngineTiny

        @Test("N19_tokensAreIdenticalOneAtATimeAllAtOnceAndOnRepeat")
        func n19DeterministicAcrossBatching() async throws {
            try await T.withRig { rig in
                let s = rig.scheduler
                func oneAtATime(_ idBase: UInt64) async throws -> [[Int]] {
                    var out: [[Int]] = []
                    for i in 0 ..< 6 {
                        let done = try await s.submit(
                            T.request(idBase + UInt64(i), prompt: i, maxTokens: 16)
                        ).value()
                        out.append(done.tokens)
                    }
                    return out
                }
                let first = try await oneAtATime(100)
                let together = try await T.runAll(
                    s, (0 ..< 6).map { T.request(200 + UInt64($0), prompt: $0, maxTokens: 16) }
                ).map(\.tokens)
                let repeated = try await oneAtATime(300)
                for i in 0 ..< 6 {
                    try #require(first[i].count == 16, "prompt \(i) did not generate 16 tokens")
                    #expect(first[i] == together[i], "prompt \(i) differs batched vs alone")
                    #expect(first[i] == repeated[i], "prompt \(i) differs on repeat")
                }
            }
        }

        @Test("N20_stopTokenCutsTheCompletionAndIsNotIncluded")
        func n20StopToken() async throws {
            try await T.withRig { rig in
                let s = rig.scheduler
                let full = try await s.submit(T.request(1, prompt: 0, maxTokens: 16)).value().tokens
                try #require(full.count == 16)
                // The design uses t3. If t3 occurs earlier in this tiny model's output, use the
                // first index k >= 1 whose token has not occurred before it.
                let cut = !full[0 ..< 3].contains(full[3])
                    ? 3 : (1 ..< 16).first { !full[0 ..< $0].contains(full[$0]) } ?? 3
                try #require(!full[0 ..< cut].contains(full[cut]), "no usable stop token in output")
                let stopped = try await s.submit(
                    T.request(2, prompt: 0, maxTokens: 16, stop: [full[cut]])
                ).value().tokens
                #expect(stopped == Array(full[0 ..< cut]))
            }
        }

        @Test("N21_aRequestRunsAfterTheCurrentPieceAndBeforeTheNextOne")
        func n21RequestWaitsOnePieceOnly() async throws {
            try await T.withRig { rig in
                let s = rig.scheduler
                let reached = Box(false)
                EngineSeam.setPieceHook(s) { index in
                    if index == 3 {
                        reached.value = true
                        Thread.sleep(forTimeInterval: 0.1)
                    }
                }
                s.attach(try T.makeTrainer(rig, adapter: "job"))
                let hit = await Tiny.waitUntil { reached.value }
                try #require(hit, "the third piece never started")
                let rid: UInt64 = 100
                let done = try await s.submit(T.request(rid, prompt: 0, maxTokens: 4)).value()
                try #require(done.tokens.count == 4)
                let log = EngineSeam.log(s)
                let starts = log.indices("pieceStart")
                try #require(starts.count >= 3)
                let slow = starts[2]
                let slowEnd = try #require(log.firstIndex(of: "pieceEnd", after: slow))
                let forward = try #require(log.first("forwardBegin", id: rid))
                #expect(forward > slowEnd, "R's forward began before the slow piece ended")
                let nextPiece = log.firstIndex(of: "pieceStart", after: slowEnd)
                #expect(
                    nextPiece == nil || nextPiece! > forward,
                    "a later piece started before R's first forward")
            }
        }

        @Test("N22_eachIdleCallThatRanWorkRanExactlyOnePiece")
        func n22OnePiecePerIdleCall() async throws {
            let rig = try T.makeRig()
            let s = rig.scheduler
            defer { try? FileManager.default.removeItem(at: rig.directory) }
            s.start()
            s.attach(try T.makeTrainer(rig, adapter: "job"))
            let reached = await Tiny.waitUntil { s.stats.piecesRun >= 50 }
            await s.stop()
            try #require(reached, "50 pieces never ran")
            let stats = s.stats
            let log = EngineSeam.log(s)
            #expect(log.count("pieceStart") == stats.piecesRun)
            #expect(log.count("pieceEnd") == stats.piecesRun)
            // Pieces never overlap: start and end alternate.
            let marks = log.events.map(\.kind).filter { $0 == "pieceStart" || $0 == "pieceEnd" }
            #expect(marks == (0 ..< marks.count).map { $0 % 2 == 0 ? "pieceStart" : "pieceEnd" })
            // With an open gate and an unfinished job every idle call runs work, except at most
            // the call that saw the stop request.
            #expect(stats.idleCalls >= stats.piecesRun)
            #expect(stats.idleCalls - stats.piecesRun <= 1)
            #expect(stats.forwards == 0, "no request was submitted")
            #expect(s.gateSkips.values.reduce(0, +) == 0)
        }

        @Test("N23_noPieceStartsBetweenARequestsSubmitAndItsFinish")
        func n23NoPieceWhileARequestIsOutstanding() async throws {
            try await T.withRig { rig in
                let s = rig.scheduler
                s.attach(try T.makeTrainer(rig, adapter: "job"))
                let warm = await Tiny.waitUntil { s.stats.piecesRun >= 2 }
                try #require(warm, "training never started")
                let delays = T.delays(count: 10, maxSeconds: 2, seed: 23)
                try await withThrowingTaskGroup(of: Void.self) { group in
                    for i in 0 ..< 10 {
                        group.addTask {
                            try await Task.sleep(nanoseconds: UInt64(delays[i] * 1e9))
                            _ = try await s.submit(T.request(UInt64(i), prompt: i, maxTokens: 4)).value()
                        }
                    }
                    try await group.waitForAll()
                }
                let log = EngineSeam.log(s)
                try #require(log.count("pieceStart") > 0)
                for i in 0 ..< 10 {
                    let id = UInt64(i)
                    let sub = try #require(log.first("submit", id: id), "no submit event for \(i)")
                    let fin = try #require(log.first("finish", id: id), "no finish event for \(i)")
                    try #require(fin > sub, "request \(i) finished before it was submitted")
                    let between = log.events[(sub + 1) ..< fin].filter { $0.kind == "pieceStart" }
                    #expect(between.isEmpty, "a piece started while request \(i) was outstanding")
                }
            }
        }

        @Test("N24_A6onEngineV2_servingRequestsLeaveTheJobsAdapterUnchanged")
        func n24A6OnTheDriver() async throws {
            try await T.withRig { rig in
                let s = rig.scheduler
                // 8 examples x 25 epochs = exactly 200 micro-steps (design: 200 micro-steps).
                let plain = AdapterID("plain"), busy = AdapterID("busy")
                try rig.bank.create(plain, config: T.rank4, seed: 77)
                try rig.bank.create(busy, config: T.rank4, seed: 77)
                let t1 = try T.makeTrainer(rig, adapter: "plain", epochs: 25, createAdapter: false)
                while !t1.isFinished { _ = try t1.microStep() }
                try #require(t1.microSteps == 200)

                let t2 = try T.makeTrainer(rig, adapter: "busy", epochs: 25, createAdapter: false)
                s.attach(t2)
                var state: UInt64 = 24
                var whileTraining = 0
                for i in 0 ..< 50 {
                    let gap = Double(T.splitmix(&state) % 40) / 1000
                    try await Task.sleep(nanoseconds: UInt64(gap * 1e9))
                    if !t2.isFinished { whileTraining += 1 }
                    _ = try await s.submit(T.request(UInt64(i), prompt: i % 12, maxTokens: 4)).value()
                }
                let finished = await Tiny.waitUntil(timeout: 300) { t2.isFinished }
                try #require(finished, "the job never finished")
                try #require(whileTraining >= 10, "only \(whileTraining) requests interrupted the job")

                #expect(t2.microSteps == 200)
                #expect(t1.optimizerUpdates == t2.optimizerUpdates)
                let a = try rig.bank.parameters(of: plain), b = try rig.bank.parameters(of: busy)
                try #require(!a.isEmpty)
                #expect(Set(a.keys) == Set(b.keys))
                for (key, x) in a {
                    #expect(Tiny.maxAbsDiff(x, b[key]!) <= 1e-6, "\(key) differs after interruptions")
                }
            }
        }

        @Test("N25_everyIdleCallLeavesEvalModeAndNoBinding")
        func n25IdleCallLeavesTheModelClean() async throws {
            let rig = try T.makeRig()
            let s = rig.scheduler
            defer { try? FileManager.default.removeItem(at: rig.directory) }
            let calls = Box(0), trainingSeen = Box(0), boundSeen = Box(0)
            nonisolated(unsafe) let model = rig.base.model as Module
            let bank = rig.bank
            EngineSeam.setIdleEndHook(s) {
                calls.update { $0 += 1 }
                if model.training { trainingSeen.update { $0 += 1 } }
                if EngineSeam.hasBinding(bank) || bank.active != nil { boundSeen.update { $0 += 1 } }
            }
            s.start()
            s.attach(try T.makeTrainer(rig, adapter: "job"))
            let reached = await Tiny.waitUntil { s.stats.piecesRun >= 20 }
            await s.stop()
            try #require(reached, "20 pieces never ran")
            #expect(calls.value >= 20, "the idle hook fired \(calls.value) times")
            #expect(trainingSeen.value == 0, "model.training was true after an idle call")
            #expect(boundSeen.value == 0, "an adapter binding was left in place after an idle call")
        }

        @Test("N26_detachJobAndWaitReturnsAfterOnePieceAndStopRefusesLaterSubmits")
        func n26DetachAndStop() async throws {
            let rig = try T.makeRig()
            let s = rig.scheduler
            defer { try? FileManager.default.removeItem(at: rig.directory) }
            s.start()

            // Part 1: detach in the middle of the first micro-step (piece 3 of many).
            let reached = Box(false)
            EngineSeam.setPieceHook(s) { index in
                if index == 3 {
                    reached.value = true
                    Thread.sleep(forTimeInterval: 0.05)
                }
            }
            let first = try T.makeTrainer(rig, adapter: "job1")
            s.attach(first)
            let hit = await Tiny.waitUntil { reached.value }
            try #require(hit, "the third piece never started")
            let clock = ContinuousClock()
            let took = await clock.measure { await s.detachJobAndWait() }
            #expect(took < .seconds(10))
            let log = EngineSeam.log(s)
            #expect(log.count("pieceStart") <= 3, "more than the one in-flight piece ran")
            #expect(log.count("pieceStart") == log.count("pieceEnd"), "a piece was still running")
            #expect(s.microStepReports.isEmpty, "a report was produced")
            #expect(first.microSteps == 0)
            #expect(first.optimizerUpdates == 0, "an update was applied")
            #expect(!first.isSuspended, "the suspended micro-step was not discarded")
            EngineSeam.setPieceHook(s, nil)

            // Part 2: stop() with a new trainer attached and one request running.
            s.attach(try T.makeTrainer(rig, adapter: "job2"))
            let handle = s.submit(T.request(1, prompt: 1, maxTokens: 64))
            let running = await Tiny.waitUntil { EngineSeam.log(s).first("firstToken", id: 1) != nil }
            try #require(running, "the request never started")
            let stopTook = await clock.measure { await s.stop() }
            #expect(stopTook < .seconds(10))
            _ = try? await handle.value()
            await #expect(throws: ULIError.stopped) {
                _ = try await s.submit(T.request(2, prompt: 2, maxTokens: 4)).value()
            }
        }

        @Test("N27_noForwardHoldsMoreThanFourDistinctAdapters")
        func n27AdapterCap() async throws {
            try await T.withRig(withStore: true, config: T.config(maxConcurrentRequests: 8)) { rig in
                let s = rig.scheduler
                let names = ["a", "b", "c", "d", "e"]
                var ids: [String: AdapterID] = [:]
                for (n, name) in names.enumerated() {
                    ids[name] = try T.addStoredAdapter(rig, name, seed: UInt64(10 + n))
                }
                // Two each for A, B, C, then one each for D and E.
                let order = ["a", "a", "b", "b", "c", "c", "d", "e"]
                var adapterOf: [UInt64: AdapterID] = [:]
                var requests: [InferenceRequest] = []
                for (i, name) in order.enumerated() {
                    adapterOf[UInt64(i)] = ids[name]
                    requests.append(
                        T.request(UInt64(i), prompt: i % 6, maxTokens: 8, adapter: ids[name]))
                }
                let done = try await T.runAll(s, requests)
                #expect(done.count == 8)
                for (i, c) in done.enumerated() { #expect(c.tokens.count == 8, "request \(i)") }

                let log = EngineSeam.log(s)
                var widest = 0
                for ev in log.events where ev.kind == "forwardBegin" {
                    let distinct = Set(ev.ids.compactMap { adapterOf[$0] }).count
                    widest = max(widest, distinct)
                    #expect(distinct <= 4, "a forward held \(distinct) distinct adapters")
                }
                #expect(widest >= 2, "adapters never shared a forward, the cap was not exercised")
                #expect(s.stats.maxDistinctAdaptersInForward <= 4)
                let eFirst = try #require(log.first("forwardBegin", id: 7))
                let someFinished = (0 ..< 7).contains { id in
                    guard let f = log.first("finish", id: UInt64(id)) else { return false }
                    return f < eFirst
                }
                #expect(someFinished, "E ran before any of A, B, C or D finished")
            }
        }

        @Test("N28_aRequestNamingTheTrainersAdapterIsNotServable")
        func n28TrainersAdapterIsNotServable() async throws {
            try await T.withRig(withStore: true) { rig in
                let s = rig.scheduler
                let t = try T.addStoredAdapter(rig, "t", seed: 5)
                s.attach(try T.makeTrainer(rig, adapter: "t", createAdapter: false))
                await #expect(throws: ULIError.adapterNotServable(t)) {
                    _ = try await s.submit(T.request(1, prompt: 0, maxTokens: 4, adapter: t)).value()
                }
            }
        }

        @Test("N29_mtpPackingAndPrefixCacheStayOff")
        func n29OffByConstruction() async throws {
            try await T.withRig { rig in
                let s = rig.scheduler
                let four = try await T.runAll(
                    s, (1 ... 4).map { T.request(UInt64($0), prompt: 0, maxTokens: 8) })
                for c in four { try #require(c.tokens.count == 8) }
                let again = try await s.submit(T.request(5, prompt: 0, maxTokens: 8)).value()
                try #require(again.tokens.count == 8)
                #expect(EngineSeam.mtpMetricsAreNil(s))
                #expect(s.stats.packedPrefillGroups == 0)
                #expect(s.stats.untargetedForwards == 0)
                #expect(EngineSeam.prefixCacheHitTokens(s, id: 5) == 0)
            }
        }

        @Test("N30_anUntargetedForwardFailsAdapterRequestsAndBaseServingContinues")
        func n30FailClosed() async throws {
            try await T.withRig(withStore: true) { rig in
                let s = rig.scheduler
                let x = try T.addStoredAdapter(rig, "x", seed: 1)
                EngineSeam.forceUntargeted(s, 1)
                let adapterHandle = s.submit(T.request(1, prompt: 0, maxTokens: 8, adapter: x))
                let baseHandle = s.submit(T.request(2, prompt: 0, maxTokens: 8))
                await #expect(throws: ULIError.adapterRowMismatch) {
                    _ = try await adapterHandle.value()
                }
                let base = try await baseHandle.value()
                #expect(base.tokens.count == 8)
            }
        }

        @Test("N32_trainingPausesWhileTheGateRefusesAndResumesAfter")
        func n32GateRefusalThenResume() async throws {
            let start = Box<Double?>(nil)
            let gate = TrainingGate(
                now: { ProcessInfo.processInfo.systemUptime },
                read: {
                    let now = ProcessInfo.processInfo.systemUptime
                    start.update { if $0 == nil { $0 = now } }
                    let low = now - start.value! < 1.0
                    return .init(
                        mlxActive: 0, mlxLimit: 1 << 40, pressure: 1,
                        freeBytes: low ? 512 << 20 : 4 << 30, swapouts: 0)
                })
            try await T.withRig(gate: gate) { rig in
                let s = rig.scheduler
                s.attach(try T.makeTrainer(rig, adapter: "job"))
                let began = await Tiny.waitUntil(timeout: 30) { start.value != nil }
                try #require(began, "the gate was never consulted")
                let t0 = start.value!
                while ProcessInfo.processInfo.systemUptime - t0 < 0.9 {
                    try await Task.sleep(nanoseconds: 10_000_000)
                }
                #expect(s.stats.piecesRun == 0, "a piece ran while the gate refused")
                #expect(s.gateSkips[.lowFree, default: 0] > 0)
                let resumed = await Tiny.waitUntil(timeout: 60) { s.stats.piecesRun > 0 }
                #expect(resumed, "training never resumed after the gate opened")
                for reason in TrainingGate.Reason.allCases where reason != .lowFree {
                    #expect(s.gateSkips[reason, default: 0] == 0, "unexpected skips for \(reason)")
                }
            }
        }

        // MARK: Review round 1 regressions (F14 findings 1 to 6)

        /// A rig whose store holds at most `maxResident` adapters.
        private func smallStoreRig(
            maxResident: Int, config: EngineSchedulerConfig = T.config(), start: Bool = true
        ) throws -> T.Rig {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("uli-engine-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let store = try AdapterStore(
                directory: directory, bank: bank, base: T.identity, maxResident: maxResident)
            let scheduler = try EngineScheduler(
                base: base, bank: bank, store: store, config: config, gate: T.openGate())
            if start { scheduler.start() }
            return T.Rig(
                base: base, bank: bank, store: store, scheduler: scheduler, directory: directory)
        }

        @Test("N39a_finding1_aNonResidentAdapterIsPinnedAtSubmitAndLoadedOutsideTheEngineQueue")
        func n39aLoadBeforeHandOver() async throws {
            try await T.withRig(withStore: true) { rig in
                let s = rig.scheduler
                let store = try #require(rig.store)
                let x = try T.addStoredAdapter(rig, "x", seed: 1)
                let handles = [
                    s.submit(T.request(1, prompt: 0, maxTokens: 8, adapter: x)),
                    s.submit(T.request(2, prompt: 1, maxTokens: 8)),
                ]
                for h in handles { _ = try await h.value() }
                let log = EngineSeam.log(s)
                let load = try #require(log.first("adapterLoad", id: 1), "no load event for x")
                let forward = try #require(log.first("forwardBegin", id: 1))
                #expect(load < forward, "x's forward began before its adapter was loaded")
                var inBracket = false
                for event in log.events {
                    if event.kind == "forwardBegin" { inBracket = true }
                    if event.kind == "forwardEnd" { inBracket = false }
                    if event.kind == "adapterLoad" {
                        #expect(!inBracket, "an adapter load ran inside a target forward bracket")
                    }
                }
                #expect(store.pinnedIDs.isEmpty, "a pin outlived its request")

                // Resident now: the next request is pinned the moment submit returns.
                let again = s.submit(T.request(3, prompt: 2, maxTokens: 64, adapter: x))
                #expect(store.pinnedIDs.contains(x), "submit did not pin the adapter")
                _ = try await again.value()
            }
        }

        @Test("N39b_finding2_residentCapBelowTheAdapterCapIsRefusedAtConstruction")
        func n39bResidentCapVsAdapterCap() throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("uli-engine-\(UUID().uuidString)", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let store = try AdapterStore(
                directory: directory, bank: bank, base: T.identity, maxResident: 2)
            do {
                _ = try EngineScheduler(
                    base: base, bank: bank, store: store, config: T.config(), gate: T.openGate())
                Issue.record("EngineScheduler.init accepted maxResident 2 with maxAdaptersPerBatch 4")
            } catch ULIError.invalidConfig {
            } catch {
                Issue.record("expected invalidConfig, got \(error)")
            }
        }

        @Test("N39c_finding3_aFailedStreamRequestDeliversNoDeltas")
        func n39cNoDeltaAfterFailure() async throws {
            var totalLate = 0
            for _ in 0 ..< 5 {
                try await T.withRig(withStore: true) { rig in
                    let s = rig.scheduler
                    let store = try #require(rig.store)
                    let x = try T.addStoredAdapter(rig, "x", seed: 1)
                    let y = try T.addStoredAdapter(rig, "y", seed: 2)
                    try store.acquire(x)
                    store.release(x)  // resident and unpinned, so x goes straight to the engine
                    let stream = s.stream(T.request(1, prompt: 0, maxTokens: 400, adapter: x))
                    let times = Box<[UInt64]>([])
                    let reader = Task.detached { () -> Error? in
                        do {
                            for try await event in stream {
                                if case .delta = event {
                                    times.update { $0.append(DispatchTime.now().uptimeNanoseconds) }
                                }
                            }
                        } catch { return error }
                        return nil
                    }
                    _ = await Tiny.waitUntil { times.value.count >= 5 }
                    EngineSeam.forceUntargeted(s, 1)
                    // Another adapter request: submit sees the fault and fails x before it returns.
                    _ = s.submit(T.request(2, prompt: 1, maxTokens: 4, adapter: y))
                    let failedAt = DispatchTime.now().uptimeNanoseconds
                    let error = await reader.value
                    totalLate += times.value.filter { $0 > failedAt }.count
                    #expect(error as? ULIError == ULIError.adapterRowMismatch)
                }
            }
            #expect(totalLate == 0, "\(totalLate) deltas arrived after the request had failed")
        }

        @Test("N39d_finding4_theIdleCallMakesNoEngineV2Call")
        func n39dIdleCallsNoEngine() async throws {
            try await T.withRig(withStore: true) { rig in
                let s = rig.scheduler
                let x = try T.addStoredAdapter(rig, "x", seed: 1)
                let reached = Box(false)
                EngineSeam.setPieceHook(s) { index in
                    if index == 1 {
                        reached.value = true
                        Thread.sleep(forTimeInterval: 0.3)
                    }
                }
                s.attach(try T.makeTrainer(rig, adapter: "job"))
                let hit = await Tiny.waitUntil { reached.value }
                try #require(hit, "the first piece never started")
                let handle = s.submit(T.request(1, prompt: 0, maxTokens: 16, adapter: x))
                EngineSeam.forceUntargeted(s, 1)
                await #expect(throws: ULIError.adapterRowMismatch) { _ = try await handle.value() }
                _ = await Tiny.waitUntil { s.stats.idleCalls > 3 }
                #expect(s.engineCallsInIdle == 0, "idle calls made \(s.engineCallsInIdle) EngineV2 calls")
            }
        }

        @Test("N39e_finding5_theTrainersAdapterStaysPinnedAndResident")
        func n39eTrainerAdapterPinned() async throws {
            var cap2 = T.config()
            cap2.maxAdaptersPerBatch = 1  // the store holds 2: the cap plus the trainer's pin
            let rig = try smallStoreRig(maxResident: 2, config: cap2)
            let s = rig.scheduler
            defer { try? FileManager.default.removeItem(at: rig.directory) }
            let store = try #require(rig.store)
            let t = try T.addStoredAdapter(rig, "t", seed: 5)
            let a = try T.addStoredAdapter(rig, "a", seed: 6)
            let b = try T.addStoredAdapter(rig, "b", seed: 7)
            // t is served once before the job attaches, so it is resident and unpinned.
            _ = try await s.submit(T.request(1, prompt: 0, maxTokens: 4, adapter: t)).value()
            #expect(store.residentIDs.contains(t))
            let trainer = try T.makeTrainer(rig, adapter: "t", createAdapter: false)
            s.attach(trainer)
            let warm = await Tiny.waitUntil { trainer.microSteps >= 1 }
            try #require(warm, "the job never trained")
            _ = try await s.submit(T.request(2, prompt: 1, maxTokens: 4, adapter: a)).value()
            _ = try await s.submit(T.request(3, prompt: 2, maxTokens: 4, adapter: b)).value()
            #expect(store.residentIDs.contains(t), "the trainer's adapter was evicted")
            let before = trainer.microSteps
            let moved = await Tiny.waitUntil { trainer.microSteps >= before + 2 }
            #expect(moved, "training stopped after the other adapters were served")
            s.detachJob()
            await s.stop()
            #expect(store.pinnedIDs.isEmpty)
        }

        @Test("N39f_finding6_stopLeavesNoAdapterPinned")
        func n39fStopUnpins() async throws {
            let rig = try smallStoreRig(maxResident: 5)
            let s = rig.scheduler
            defer { try? FileManager.default.removeItem(at: rig.directory) }
            let store = try #require(rig.store)
            let t = try T.addStoredAdapter(rig, "t", seed: 5)
            let x = try T.addStoredAdapter(rig, "x", seed: 6)
            _ = try await s.submit(T.request(1, prompt: 0, maxTokens: 4, adapter: t)).value()
            let reached = Box(false)
            EngineSeam.setPieceHook(s) { index in
                if index == 1 {
                    reached.value = true
                    Thread.sleep(forTimeInterval: 0.2)
                }
            }
            s.attach(try T.makeTrainer(rig, adapter: "t", createAdapter: false))
            let hit = await Tiny.waitUntil { reached.value }
            try #require(hit, "the first piece never started")
            let pending = s.submit(T.request(2, prompt: 1, maxTokens: 64, adapter: x))
            await s.stop()
            _ = try? await pending.value()
            #expect(store.pinnedIDs.isEmpty, "pinned after stop: \(store.pinnedIDs)")
            await #expect(throws: ULIError.stopped) {
                _ = try await s.submit(T.request(3, prompt: 0, maxTokens: 4, adapter: x)).value()
            }
            #expect(store.pinnedIDs.isEmpty, "a submit after stop pinned an adapter")
        }

        // MARK: Review round 2 (amendment 4 and test gaps)

        @Test("N40a_amendment4_1_anAdapterLoadRunsAtAForwardBoundaryUnderContinuousLoad")
        func n40aBoundaryLoad() async throws {
            try await T.withRig(withStore: true) { rig in
                let s = rig.scheduler
                let x = try T.addStoredAdapter(rig, "x", seed: 1)
                let running = Box(true)
                let nextID = Box<UInt64>(1000)
                // Three overlapping base streams: the engine never goes idle.
                let load = Task.detached {
                    await withTaskGroup(of: Void.self) { g in
                        for lane in 0 ..< 3 {
                            g.addTask {
                                try? await Task.sleep(nanoseconds: UInt64(lane) * 5_000_000)
                                while running.value {
                                    var id: UInt64 = 0
                                    nextID.update { $0 += 1; id = $0 }
                                    _ = try? await s.submit(
                                        T.request(id, prompt: lane, maxTokens: 48)).value()
                                }
                            }
                        }
                    }
                }
                try await Task.sleep(nanoseconds: 100_000_000)
                let finishedWhileLoaded = Box<Bool?>(nil)
                let handle = s.submit(T.request(1, prompt: 3, maxTokens: 4, adapter: x))
                let waiter = Task.detached {
                    _ = try? await handle.value()
                    finishedWhileLoaded.value = running.value
                }
                _ = await Tiny.waitUntil(timeout: 4) { finishedWhileLoaded.value != nil }
                running.value = false
                await load.value
                await waiter.value
                #expect(
                    finishedWhileLoaded.value == true,
                    "the adapter request did not finish while base load continued")
                let log = EngineSeam.log(s)
                let at = try #require(log.first("adapterLoad", id: 1), "no load event")
                var previous: String?
                for event in log.events[..<at].reversed()
                where event.kind == "forwardBegin" || event.kind == "forwardEnd" {
                    previous = event.kind
                    break
                }
                #expect(previous == "forwardEnd", "the load did not follow a forwardEnd")
                if let next = log.events[(at + 1)...].first(where: {
                    $0.kind == "forwardBegin" || $0.kind == "forwardEnd" || $0.kind == "pieceStart"
                }) {
                    #expect(next.kind != "forwardEnd", "the load sat inside a bracket")
                }
                let ms = s.loadDurationsNanos.map { Double($0) / 1e6 }
                print("N40a load pause ms: \(ms)")
            }
        }

        @Test("N40b_amendment4_2_residentCapEqualToTheAdapterCapIsRefused")
        func n40bResidentCapPlusOne() async throws {
            for (resident, ok) in [(4, false), (5, true)] {
                let base = try Tiny.makeBase()
                let bank = try AdapterBank(base: base)
                let directory = FileManager.default.temporaryDirectory
                    .appendingPathComponent("uli-engine-\(UUID().uuidString)", isDirectory: true)
                defer { try? FileManager.default.removeItem(at: directory) }
                let store = try AdapterStore(
                    directory: directory, bank: bank, base: T.identity, maxResident: resident)
                do {
                    let s = try EngineScheduler(
                        base: base, bank: bank, store: store, config: T.config(),
                        gate: T.openGate())
                    await s.stop()
                    #expect(ok, "maxResident \(resident) with cap 4 was accepted")
                } catch ULIError.invalidConfig {
                    #expect(!ok, "maxResident \(resident) with cap 4 was refused")
                }
            }
        }
    }
}
