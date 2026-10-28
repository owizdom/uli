// Design 0001 invariants 6 and 7 through Scheduler, and spec tests A5 and A6 at tiny scale.

import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import ULINode

extension NodeSuite {
    @Suite("Scheduler")
    struct SchedulerTests {
        static let rank4 = AdapterConfig(rank: 4)

        static func request(_ i: Int, maxTokens: Int = 12) -> InferenceRequest {
            InferenceRequest(id: UInt64(i), promptTokens: Tiny.prompt(i), maxTokens: maxTokens)
        }

        /// A job long enough to still be running while requests arrive.
        static func longJob(
            _ base: BaseModel, _ bank: AdapterBank, adapter: String = "job"
        ) throws -> Trainer {
            let id = AdapterID(adapter)
            try bank.create(id, config: rank4, seed: 3)
            return try Trainer(
                base: base, bank: bank, adapter: id, examples: Tiny.examples(24),
                config: TrainingConfig(
                    maxTokens: 16, accumulation: 2, learningRate: 0.01, seed: 9, epochs: 100))
        }

        @Test("scheduler_greedyCompletionHasRequestedLengthAndOrderedTimes")
        func completionShape() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let done = try await Tiny.withScheduler(base: base, bank: bank) {
                try await Tiny.run($0, Self.request(1, maxTokens: 10))
            }
            #expect(done.tokens.count == 10)
            #expect(done.enqueuedNanos <= done.firstTokenNanos)
            #expect(done.firstTokenNanos <= done.finishedNanos)
        }

        @Test("scheduler_greedyIsDeterministic")
        func greedyIsDeterministic() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let (a, b) = try await Tiny.withScheduler(base: base, bank: bank) { s in
                let a = try await Tiny.run(s, Self.request(2, maxTokens: 16))
                let b = try await Tiny.run(s, Self.request(2, maxTokens: 16))
                return (a, b)
            }
            #expect(a.tokens == b.tokens)
        }

        @Test("invariant7_waitingRequestsRunBeforeTheNextMicroStep")
        func waitingRequestRunsBeforeNextMicroStep() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let trainer = try Self.longJob(base, bank)
            try await Tiny.withScheduler(base: base, bank: bank) { s in
                s.attach(trainer)
                let warm = await Tiny.waitUntil { s.microStepReports.count >= 2 }
                try #require(warm, "the job never trained in the gaps")

                for round in 0 ..< 4 {
                    let before = s.microStepReports.count
                    let handles = (0 ..< 3).map { s.submit(Self.request(round * 3 + $0, maxTokens: 6)) }
                    for h in handles { _ = try await h.value() }
                    // At most the micro-step already running when the burst arrived
                    // may finish; none starts while a request is waiting or running.
                    let during = s.microStepReports.count - before
                    #expect(during <= 1, "round \(round): \(during) micro-steps ran inside the burst")
                }
                s.detachJob()
            }
        }

        @Test("invariant7_requestsQueuedBeforeStartRunBeforeAnyMicroStep")
        func queuedRequestsRunFirst() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let trainer = try Self.longJob(base, bank)
            let s = Scheduler(base: base, bank: bank)
            s.attach(trainer)
            let handles = (0 ..< 3).map { s.submit(Self.request($0, maxTokens: 6)) }
            s.start()
            do {
                for h in handles { _ = try await h.value() }
                #expect(
                    s.microStepReports.count <= 1,
                    "\(s.microStepReports.count) micro-steps ran while requests were waiting")
                s.detachJob()
            } catch {
                s.detachJob()
                await s.stop()
                throw error
            }
            await s.stop()
        }

        /// Test double for the MLX memory reader: `free` toggles between plenty and none.
        final class FakeMemory: @unchecked Sendable {
            private let lock = NSLock()
            private var enough = false
            var isEnough: Bool {
                get { lock.withLock { enough } }
                set { lock.withLock { enough = newValue } }
            }
            var reader: @Sendable () -> (active: Int, limit: Int) {
                { [self] in
                    isEnough ? (active: 1_000, limit: 100_000_000_000) : (active: 99_999_000_000, limit: 100_000_000_000)
                }
            }
        }

        @Test("F2_memoryCheck_noMicroStepWhenMemoryShortServingContinuesTrainingResumes")
        func memoryGatesTraining() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let trainer = try Self.longJob(base, bank)
            let mem = FakeMemory()
            let s = Scheduler(base: base, bank: bank, trainingHeadroomBytes: 1_500_000_000, memory: mem.reader)
            s.start()
            s.attach(trainer)
            do {
                let skipped = await Tiny.waitUntil { s.memorySkips >= 1 }
                try #require(skipped, "no skip was recorded while memory was short")
                #expect(s.microStepReports.isEmpty, "a micro-step ran without memory headroom")
                for i in 0 ..< 2 {
                    let done = try await Tiny.run(s, Self.request(i, maxTokens: 6))
                    #expect(done.tokens.count == 6)
                }
                #expect(s.microStepReports.isEmpty, "a micro-step ran without memory headroom")
                let skipsBefore = s.memorySkips
                mem.isEnough = true
                let resumed = await Tiny.waitUntil { s.microStepReports.count >= 2 }
                try #require(resumed, "training did not resume when memory became available")
                #expect(s.memorySkips >= skipsBefore)
                s.detachJob()
            } catch {
                s.detachJob()
                await s.stop()
                throw error
            }
            await s.stop()
        }

        @Test("F2_memoryCheck_headroomIsAddedToActiveMemory")
        func headroomCounts() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let trainer = try Self.longJob(base, bank)
            // 400 bytes free; headroom 1000 bytes: must skip. Headroom 100: must train.
            let tight = Scheduler(
                base: base, bank: bank, trainingHeadroomBytes: 1_000,
                memory: { (active: 600, limit: 1_000) })
            tight.start()
            tight.attach(trainer)
            let skipped = await Tiny.waitUntil { tight.memorySkips >= 1 }
            tight.detachJob()
            await tight.stop()
            try #require(skipped)
            #expect(tight.microStepReports.isEmpty)

            let roomy = Scheduler(
                base: base, bank: bank, trainingHeadroomBytes: 100,
                memory: { (active: 600, limit: 1_000) })
            roomy.start()
            roomy.attach(trainer)
            let trained = await Tiny.waitUntil { roomy.microStepReports.count >= 1 }
            roomy.detachJob()
            await roomy.stop()
            #expect(trained)
            #expect(roomy.memorySkips == 0)
        }

        @Test("F4_detachJobAndWait_returnsAfterInFlightMicroStepFinishes")
        func detachAndWaitDrains() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let trainer = try Self.longJob(base, bank)
            try await Tiny.withScheduler(base: base, bank: bank) { s in
                for trial in 0 ..< 5 {
                    s.attach(trainer)
                    let seen = s.microStepReports.count
                    let running = await Tiny.waitUntil { s.microStepReports.count > seen }
                    try #require(running, "trial \(trial): the job never trained")
                    await s.detachJobAndWait()
                    let returned = DispatchTime.now().uptimeNanoseconds
                    let atReturn = s.microStepReports
                    #expect(
                        atReturn.allSatisfy { $0.endNanos <= returned },
                        "trial \(trial): a report ends after detachJobAndWait returned")
                    try await Task.sleep(nanoseconds: 150_000_000)
                    #expect(
                        s.microStepReports.count == atReturn.count,
                        "trial \(trial): a micro-step finished or ran after detachJobAndWait returned")
                }
            }
        }

        // MARK: Discarding a suspended micro-step (design 0003, amendments 5 and 10)

        /// A trainer with a micro-step suspended after one piece, made on this thread
        /// before any scheduler exists.
        static func suspendedJob(_ base: BaseModel, _ bank: AdapterBank, adapter: String) throws -> Trainer {
            let trainer = try longJob(base, bank, adapter: adapter)
            let out = try trainer.advance(shouldYield: { true })
            try #require(out == nil && trainer.isSuspended, "the micro-step did not suspend")
            return trainer
        }

        @Test("R2_1_detachJob_discardsSuspendedMicroStepOnTheLoop")
        func detachJobDiscards() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let trainer = try Self.suspendedJob(base, bank, adapter: "job")
            let s = Scheduler(base: base, bank: bank)
            s.attach(trainer)
            s.detachJob()
            s.start()
            let discarded = await Tiny.waitUntil(timeout: 10) { !trainer.isSuspended }
            await s.stop()
            #expect(discarded, "the suspended micro-step of a detached job was not discarded")
            #expect(trainer.microSteps == 0 && trainer.optimizerUpdates == 0)
            #expect(s.microStepReports.isEmpty)
        }

        @Test("R2_1_detachJobAndWait_discardsSuspendedMicroStepOnTheLoop")
        func detachJobAndWaitDiscards() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let trainer = try Self.suspendedJob(base, bank, adapter: "job")
            let s = Scheduler(base: base, bank: bank)
            s.attach(trainer)
            await s.detachJobAndWait()
            s.start()
            let discarded = await Tiny.waitUntil(timeout: 10) { !trainer.isSuspended }
            await s.stop()
            #expect(discarded, "the suspended micro-step of a detached job was not discarded")
            #expect(s.microStepReports.isEmpty)
        }

        @Test("R2_1_attachingAnotherTrainer_discardsTheReplacedTrainersSuspendedMicroStep")
        func attachOtherDiscards() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let old = try Self.suspendedJob(base, bank, adapter: "old")
            let other = try Self.longJob(base, bank, adapter: "other")
            let s = Scheduler(base: base, bank: bank)
            s.attach(old)
            s.attach(other)
            s.start()
            let discarded = await Tiny.waitUntil(timeout: 10) { !old.isSuspended }
            s.detachJob()
            await s.stop()
            #expect(discarded, "the replaced trainer's suspended micro-step was not discarded")
            #expect(old.microSteps == 0)
        }

        @Test("R2_1_reattachingTheSameTrainerKeepsItsSuspendedMicroStep")
        func reattachSameKeeps() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let trainer = try Self.suspendedJob(base, bank, adapter: "job")
            let s = Scheduler(base: base, bank: bank)
            s.attach(trainer)
            s.attach(trainer)
            s.start()
            let trained = await Tiny.waitUntil(timeout: 20) { s.microStepReports.count >= 1 }
            s.detachJob()
            await s.stop()
            #expect(trained, "attaching the same trainer twice dropped its progress")
        }

        // MARK: A request while the update piece is next (design 0003, amendment 8)

        @Test("amendment8_requestSubmittedBeforeTheUpdatePieceIsServedBeforeIt")
        func requestBeforeUpdatePiece() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let id = AdapterID("job")
            try bank.create(id, config: Self.rank4, seed: 3)
            let trainer = try Trainer(
                base: base, bank: bank, adapter: id, examples: Tiny.examples(24),
                config: TrainingConfig(
                    maxTokens: 16, accumulation: 1, learningRate: 0.01, seed: 9, epochs: 100))
            // Run every piece but the update here; the next piece is the update.
            var asks = 0
            let first = try trainer.advance(shouldYield: {
                asks += 1
                return asks == 2 * 4 * 2 + 2
            })
            try #require(first == nil && trainer.isSuspended, "no yield point before the update piece")
            let s = Scheduler(base: base, bank: bank)
            s.attach(trainer)
            let handle = s.submit(Self.request(1, maxTokens: 4))
            s.start()
            let done = try await handle.value()
            let trained = await Tiny.waitUntil(timeout: 20) { s.microStepReports.count >= 1 }
            s.detachJob()
            await s.stop()
            try #require(trained)
            let report = s.microStepReports[0]
            #expect(done.tokens.count == 4)
            #expect(
                done.finishedNanos <= report.endNanos,
                "the update piece ran before the waiting request finished")
            #expect(report.pieces == 2 * 4 * 2 + 3)
        }

        @Test("A5tiny_baseOutputsIdenticalWithTrainerAttachedMidJob")
        func baseOutputsUnaffectedByTrainer() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let requests = (0 ..< 8).map { Self.request($0, maxTokens: 24) }

            let baseline = try await Tiny.withScheduler(base: base, bank: bank) { s in
                var out: [[Int]] = []
                for r in requests { out.append(try await Tiny.run(s, r).tokens) }
                return out
            }

            let trainer = try Self.longJob(base, bank)
            let job = AdapterID("job")
            let initial = Tiny.snapshot(try bank.parameters(of: job))
            let (withTrainer, stepsBefore, stepsAfter) = try await Tiny.withScheduler(
                base: base, bank: bank
            ) { s in
                s.attach(trainer)
                let warm = await Tiny.waitUntil { s.microStepReports.count >= 3 }
                try #require(warm, "the job never trained in the gaps")
                let before = s.microStepReports.count
                var out: [[Int]] = []
                for r in requests { out.append(try await Tiny.run(s, r).tokens) }
                let mid = await Tiny.waitUntil { s.microStepReports.count > before }
                try #require(mid, "the job stopped training after the requests")
                s.detachJob()
                return (out, before, s.microStepReports.count)
            }

            try #require(!trainer.isFinished, "the job must be mid-flight, not finished")
            #expect(stepsAfter > stepsBefore)
            let trained = try bank.parameters(of: job)
            #expect(
                initial.contains { key, was in !Tiny.same(was, trained[key]!) },
                "the attached job did not change its adapter")
            #expect(withTrainer == baseline)
        }

        @Test("A6tiny_servingRequestsInterruptingTheJobLeaveItsAdapterUnchanged")
        func interruptedJobMatchesUninterrupted() async throws {
            let base = try Tiny.makeBase()
            let bank = try AdapterBank(base: base)
            let config = TrainingConfig(
                maxTokens: 16, accumulation: 2, learningRate: 0.02, seed: 5, epochs: 2)
            let examples = Tiny.examples(16)
            let plain = AdapterID("plain"), busy = AdapterID("busy")
            try bank.create(plain, config: Self.rank4, seed: 77)
            try bank.create(busy, config: Self.rank4, seed: 77)

            let t1 = try Trainer(
                base: base, bank: bank, adapter: plain, examples: examples, config: config)
            while !t1.isFinished { _ = try t1.microStep() }

            let t2 = try Trainer(
                base: base, bank: bank, adapter: busy, examples: examples, config: config)
            try await Tiny.withScheduler(base: base, bank: bank) { s in
                s.attach(t2)
                var interrupts = 0
                while !t2.isFinished && interrupts < 200 {
                    let seen = s.microStepReports.count
                    _ = await Tiny.waitUntil(timeout: 5) {
                        s.microStepReports.count > seen || t2.isFinished
                    }
                    if t2.isFinished { break }
                    _ = try await Tiny.run(s, Self.request(interrupts, maxTokens: 4))
                    interrupts += 1
                }
                let finished = await Tiny.waitUntil { t2.isFinished }
                try #require(finished, "the interrupted job never finished")
                try #require(interrupts >= 3, "only \(interrupts) requests interrupted the job")
            }

            #expect(t1.microSteps == t2.microSteps)
            #expect(t1.optimizerUpdates == t2.optimizerUpdates)
            let a = try bank.parameters(of: plain), b = try bank.parameters(of: busy)
            try #require(!a.isEmpty)
            #expect(Set(a.keys) == Set(b.keys))
            for (key, x) in a {
                #expect(Tiny.maxAbsDiff(x, b[key]!) <= 1e-6, "\(key) differs after interruptions")
            }
        }
    }
}
